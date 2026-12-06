"""Tests for member names in the role tables of the built report, and the print layout."""

from pathlib import Path

from test_build_report import TODAY, ai_file, make_repo

from scripts import build_report
from scripts.build_report import build_markdown, people_by_member, with_names

ROLE_TABLE = "| Member | GitHub | Task |\n|---|---|---|\n| M1 | ada | code |\n| M2 | bo | docs |\n"
PEOPLE = {"M1": ("Ada *Test*", "S-001"), "M2": ("", "not set")}
NOT_SET = "**not set**"
AI_TABLE = (
    "| Tool | What for | Part | Member | How checked |\n|---|---|---|---|---|\n| t | w | p | M1 | h |\n"
)


def test_people_by_member_maps_member_to_name_and_id(tmp_path):
    path = tmp_path / "ROLES.md"
    path.write_text(
        "| Member | Name | Student ID |\n|---|---|---|\n| M1 | Ada | S-1 |\n| M2 | Bo |\n", "utf-8"
    )
    assert people_by_member(path) == {"M1": ("Ada", "S-1"), "M2": ("Bo", "")}


def test_with_names_inserts_escaped_name_after_member():
    out = with_names(ROLE_TABLE, PEOPLE, ("Name",)).splitlines()
    assert out == [
        "| Member | Name | GitHub | Task |",
        "| --- | --- | --- | --- |",
        "| M1 | Ada \\*Test\\* | ada | code |",
        f"| M2 | {NOT_SET} | bo | docs |",
    ]


def test_with_names_member_missing_from_people_is_not_set():
    out = with_names(ROLE_TABLE, {}, ("Name",)).splitlines()
    assert out[2] == f"| M1 | {NOT_SET} | ada | code |"


def test_with_names_inserts_both_columns_in_order():
    out = with_names(ROLE_TABLE, PEOPLE, ("Name", "Student ID")).splitlines()
    assert out[0] == "| Member | Name | Student ID | GitHub | Task |"
    assert out[1].count("---") == 5
    assert out[2] == "| M1 | Ada \\*Test\\* | S\\-001 | ada | code |"
    assert out[3] == f"| M2 | {NOT_SET} | {NOT_SET} | bo | docs |"


def test_with_names_leaves_other_tables_and_text_alone():
    no_github = "| Member | Task |\n|---|---|\n| M1 | x |\n"
    has_name = "| Member | GitHub | Name |\n|---|---|---|\n| M1 | a |  Ada |\n"
    text = f"Intro  text\n\n{no_github}\n{has_name}\n{AI_TABLE}\ntail\n"
    assert with_names(text, PEOPLE, ("Name",)) == text


def test_with_names_text_around_a_role_table_is_unchanged():
    out = with_names(f"before |x|\n\n{ROLE_TABLE}\nafter  \n", PEOPLE, ("Name",))
    assert out.startswith("before |x|\n\n| Member | Name | GitHub")
    assert out.endswith("| docs |\n\nafter  \n")


def test_with_names_changes_two_role_tables():
    out = with_names(f"{ROLE_TABLE}\ntext\n\n{ROLE_TABLE}", PEOPLE, ("Name",))
    assert out.count("| Member | Name | GitHub | Task |") == 2


def roles_repo(tmp_path: Path, local: bool = True, sections: dict[str, str] | None = None) -> Path:
    root = make_repo(tmp_path, sections)
    docs = root / "docs"
    (docs / "ROLES.md").write_text(
        "| Member | GitHub | Task |\n|---|---|---|\n| M1 | pubgh | pubtask |\n", "utf-8"
    )
    if local:
        (docs / "ROLES.local.md").write_text(
            "| Member | Name | Student ID | GitHub | Task |\n|---|---|---|---|---|\n"
            "| M1 | Ada | S1 | localgh | localtask |\n",
            "utf-8",
        )
    return root


def test_build_markdown_has_no_appendix_a(tmp_path):
    root = roles_repo(tmp_path)
    ai_file(root / "docs" / "ai_usage", "M1.md", "| Tool | Use |\n|---|---|\n| aaa | bbb |\n")
    md = build_markdown(root, TODAY, None)
    assert "Appendix A" not in md
    assert "| aaa | bbb |" not in md


def test_appendix_b_rows_from_tracked_file_names_from_local_file(tmp_path):
    md = build_markdown(roles_repo(tmp_path), TODAY, None)
    appendix = md[md.index("# Appendix B") :]
    assert "| Member | Name | Student ID | GitHub | Task |" in appendix
    assert "| M1 | Ada | S1 | pubgh | pubtask |" in appendix
    assert "localgh" not in appendix and "localtask" not in appendix


def test_appendix_b_without_local_file_names_are_not_set(tmp_path):
    md = build_markdown(roles_repo(tmp_path, local=False), TODAY, None)
    assert f"| M1 | {NOT_SET} | {NOT_SET} | pubgh | pubtask |" in md


def test_section_role_table_gets_name_but_no_student_id(tmp_path):
    root = roles_repo(tmp_path, sections={"01_a.md": f"# A\n\n{ROLE_TABLE}"})
    md = build_markdown(root, TODAY, None)
    section = md[md.index("# A\n") : md.index("# Appendix B")]
    assert "| M1 | Ada | ada | code |" in section
    assert "Student ID" not in section


def test_html_page_style_has_print_layout_rules():
    page = build_report.html_page("# T\n", "t")
    assert "max-height: 240mm" in page
    assert "break-inside: avoid" in page
    assert "break-after: avoid" in page
    assert "a { overflow-wrap: anywhere; }" in page  # a long reference URL must not widen the printed page
