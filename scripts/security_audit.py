"""Security audit table: the result of each attack case of tests/acceptance/attack_cases.yaml, read from the
JUnit XML file of a tests/security run.

Owner: M7. What it must return is in docs/tasks/M7.md.
"""

from pathlib import Path


def render_audit(junit_xml: Path, cases_yaml: Path) -> str:
    """Markdown table with columns id | category | attack | expected | result, one row per attack case."""
    raise NotImplementedError("M7: see docs/tasks/M7.md")
