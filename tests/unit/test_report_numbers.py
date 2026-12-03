"""Number extraction and result matching for the report build."""

import json
from decimal import Decimal

import pytest

from scripts.report_numbers import Found, check_sections, find_numbers, matches, result_values


def texts(markdown: str) -> list[str]:
    return [f.text for f in find_numbers(markdown)]


def dec(*values: str) -> list[Decimal]:
    return [Decimal(v) for v in values]


# ---------------------------------------------------------------- A1 what counts as a number


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("42", ["42"]),
        ("0.87 and 87.3%", ["0.87", "87.3%"]),
        ("1,234", ["1,234"]),
        ("12,345,678 rows", ["12,345,678"]),
        ("210, 180", ["210", "180"]),
        ("1,23", ["1", "23"]),
        ("size 384.", ["384"]),
        ("64KiB and 1g", ["64", "1"]),
        ("M2 v1.5 rdl_2 x.5 a9", []),
        ("A-0001", ["0001"]),
        ("-0.5 and +3", ["0.5", "3"]),
        ("127.0.0.1", ["127.0"]),
    ],
)
def test_number_shapes(line, expected):
    assert texts(line) == expected


def test_found_carries_line_and_text():
    found = find_numbers("none here\n\nvalue 0.87 and 5")
    assert found == [Found(3, "0.87"), Found(3, "5")]


def test_found_is_frozen():
    with pytest.raises(AttributeError):
        Found(1, "2").line = 3  # type: ignore[misc]


# ---------------------------------------------------------------- A2 exclusions


def test_fenced_code_ignored_with_line_numbers_kept():
    md = "```\n12\n```\n13"
    assert find_numbers(md) == [Found(4, "13")]


def test_mermaid_and_tilde_fences_ignored():
    md = "```mermaid\nA --> B 77\n```\n~~~\n55\n~~~\n99"
    assert texts(md) == ["99"]


def test_inline_code_numbers_reported():
    assert texts("use `0.5` here") == ["0.5"]


def test_urls_ignored():
    assert texts("see https://example.com/v2/123 and 45") == ["45"]
    assert texts("(http://x.org/9/8) 7") == ["7"]


def test_link_target_ignored_but_text_scanned():
    assert texts("[a](../2/3) 7") == ["7"]
    assert texts("[Fig 3](x/4)") == ["3"]


def test_arxiv_ids_ignored():
    assert texts("arXiv 2401.12345 and 2401.12345v2 and 2401.1234") == []


@pytest.mark.parametrize(
    "line",
    [
        "2026-12-03",
        "2026-12-03T10:20:30Z",
        "3 Dec 2026",
        "Dec 3, 2026",
        "14 March",
        "March 14",
        "year 2026",
        "1900 and 2099",
    ],
)
def test_dates_and_years_ignored(line):
    assert texts(line) == []


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("2,026", ["2,026"]),
        ("2026.5", ["2026.5"]),
        ("2026%", ["2026%"]),
        ("1899 and 2100", ["1899", "2100"]),
        ("3 items", ["3"]),
    ],
)
def test_year_rule_is_only_for_plain_integers(line, expected):
    assert texts(line) == expected


def test_heading_numbering_ignored():
    assert texts("## 4.1 Title") == []
    assert texts("# Section 4 — Title") == []


def test_later_numbers_in_heading_reported():
    assert texts("## AUROC 0.77") == ["0.77"]
    assert texts("## 4.1 AUROC 0.77") == ["0.77"]


def test_list_ordinals_ignored_other_numbers_reported():
    assert texts("10. item") == []
    assert texts("  3) item 5") == ["5"]
    assert texts("1. top 0.5 and 12") == ["0.5", "12"]


def test_decimal_at_line_start_is_not_an_ordinal():
    assert texts("10.5 units") == ["10.5"]


def test_section_references_ignored_anywhere():
    assert texts("see Section 7.1 and section 5 and 9") == ["9"]


def test_html_comment_ignored_across_lines():
    md = "<!-- a 12\n  13 -->\n14"
    assert find_numbers(md) == [Found(3, "14")]


def test_single_line_comment_ignored():
    assert texts("x <!-- 12 --> 13") == ["13"]


# ---------------------------------------------------------------- A3 result values


def write(path, text):
    path.write_text(text, encoding="utf-8")


def test_json_numeric_leaves_recursively(tmp_path):
    write(tmp_path / "r.json", json.dumps({"a": 0.1, "b": [{"c": -0.5}, 3], "d": {"e": 10**20}}))
    values = result_values(tmp_path)
    assert sorted(values) == sorted(dec("0.1", "0.5", "3", str(10**20)))


def test_json_float_is_decimal_of_text(tmp_path):
    write(tmp_path / "r.json", '{"a": 0.1}')
    assert result_values(tmp_path) == [Decimal("0.1")]
    assert str(result_values(tmp_path)[0]) == "0.1"


def test_json_booleans_are_not_values(tmp_path):
    write(tmp_path / "r.json", '{"a": true}')
    assert result_values(tmp_path) == []
    assert matches("1", result_values(tmp_path)) is False
    assert matches("0", result_values(tmp_path)) is False


def test_numbers_in_json_strings_count(tmp_path):
    write(tmp_path / "r.json", '{"s": "AUROC 0.77 over 1,234 rows in 2026"}')
    values = result_values(tmp_path)
    assert {Decimal("0.77"), Decimal("1234"), Decimal("2026")} <= set(values)


def test_md_result_file_counts_without_exclusions(tmp_path):
    write(tmp_path / "notes.md", "year 2026 and 0.5\n```\n7\n```\n")
    assert {Decimal("2026"), Decimal("0.5"), Decimal("7")} <= set(result_values(tmp_path))


def test_broken_json_falls_back_to_text_numbers(tmp_path):
    write(tmp_path / "bad.json", "{broken 0.42, 7")
    values = result_values(tmp_path)
    assert {Decimal("0.42"), Decimal("7")} <= set(values)


def test_other_files_and_subfolders_ignored(tmp_path):
    write(tmp_path / "a.txt", "99")
    (tmp_path / "sub").mkdir()
    write(tmp_path / "sub" / "b.json", "[88]")
    write(tmp_path / "c.json", "[1]")
    assert result_values(tmp_path) == [Decimal(1)]


def test_missing_results_dir_gives_empty(tmp_path):
    assert result_values(tmp_path / "nope") == []


def test_files_read_in_sorted_order(tmp_path):
    write(tmp_path / "b.json", "[2]")
    write(tmp_path / "a.json", "[1]")
    assert result_values(tmp_path) == dec("1", "2")


# ---------------------------------------------------------------- A4 matches


def test_rounds_to_written_decimals():
    assert matches("0.87", dec("0.8734")) is True
    assert matches("0.88", dec("0.8734")) is False
    assert matches("0.873", dec("0.8734")) is True


def test_rounding_is_half_up_with_decimal():
    assert matches("0.88", dec("0.875")) is True
    assert matches("0.87", dec("0.865")) is True
    assert matches("0.86", dec("0.865")) is False
    assert matches("2.68", dec("2.675")) is True


def test_trailing_zero_decimal():
    assert matches("0.80", dec("0.8")) is True
    assert matches("12.50", dec("12.5")) is True


def test_percent_matches_fraction_and_percent_values():
    assert matches("87.3%", dec("0.873")) is True
    assert matches("87.3%", dec("0.8734")) is True
    assert matches("87.3%", dec("87.3")) is True
    assert matches("87.3%", dec("0.883")) is False


def test_integer_percent_scales_the_value():
    assert matches("87%", dec("0.873")) is True
    assert matches("50%", dec("0.5")) is True
    assert matches("87%", dec("0.97")) is False


def test_plain_decimal_does_not_match_scaled_value():
    assert matches("87.3", dec("0.873")) is False
    assert matches("0.873", dec("87.3")) is False


def test_plain_integer_needs_equal_value():
    assert matches("437", dec("437")) is True
    assert matches("437", dec("437.2")) is False
    assert matches("1", dec("0.97")) is False
    assert matches("5", dec("5.0")) is True


def test_thousands_commas_are_dropped():
    assert matches("1,234", dec("1234")) is True
    assert matches("1,234.5", dec("1234.5")) is True
    assert matches("1,234", dec("1.234")) is False


def test_any_value_may_match_and_none_means_false():
    assert matches("0.87", dec("0.1", "0.8734", "9")) is True
    assert matches("0.87", []) is False
    assert matches("0.87", iter(dec("0.8734"))) is True


# ---------------------------------------------------------------- A5 check_sections


def make_project(tmp_path, sections, results):
    sec_dir = tmp_path / "sections"
    res_dir = tmp_path / "results"
    sec_dir.mkdir()
    res_dir.mkdir()
    paths = []
    for name, text in sections.items():
        write(sec_dir / name, text)
        paths.append(sec_dir / name)
    for name, text in results.items():
        write(res_dir / name, text)
    return paths, res_dir


def test_warning_format_names_file_line_and_number(tmp_path):
    body = "\n" * 6 + "line seven has 0.95 and 0.87\n"
    paths, res = make_project(tmp_path, {"05_2_ragas.md": body}, {"r.json": '{"x": 0.8734}'})
    assert check_sections(paths, res) == ["05_2_ragas.md:7: 0.95"]


def test_matching_numbers_give_no_warning(tmp_path):
    paths, res = make_project(tmp_path, {"a.md": "AUROC 87.3% and 1,234\n"}, {"r.json": '[0.873, 1234]'})
    assert check_sections(paths, res) == []


def test_order_is_file_as_given_then_line(tmp_path):
    paths, res = make_project(
        tmp_path,
        {"a.md": "x\n0.11\n0.12 0.13\n", "b.md": "0.21\n"},
        {"r.json": "[]"},
    )
    assert check_sections([paths[1], paths[0]], res) == [
        "b.md:1: 0.21",
        "a.md:2: 0.11",
        "a.md:3: 0.12",
        "a.md:3: 0.13",
    ]


def test_excluded_numbers_are_not_warned(tmp_path):
    md = "## 4.1 Title\n\n```\n77\n```\nin 2026 see Section 9\n"
    paths, res = make_project(tmp_path, {"a.md": md}, {})
    assert check_sections(paths, res) == []


def test_missing_results_dir_warns_for_every_number(tmp_path):
    paths, _ = make_project(tmp_path, {"a.md": "value 0.5\n"}, {})
    assert check_sections(paths, tmp_path / "none") == ["a.md:1: 0.5"]


def test_non_ascii_section_is_read_as_utf8(tmp_path):
    paths, res = make_project(tmp_path, {"a.md": "Résumé — 0.5\n"}, {"r.json": "[]"})
    assert check_sections(paths, res) == ["a.md:1: 0.5"]


def test_unreadable_section_raises_oserror(tmp_path):
    with pytest.raises(OSError):
        check_sections([tmp_path / "missing.md"], tmp_path)
