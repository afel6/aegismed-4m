"""Security audit table: the result of each attack case of tests/acceptance/attack_cases.yaml, read from the
JUnit XML file of a tests/security run.

Owner: M7. What it must return is in docs/tasks/M7.md.

To write docs/security_audit.md, run the security tests against the seeded database, then this script, both
from the repo root:

    python -m pytest tests/security -v --junitxml=eval/results/security_junit.xml
    python -m scripts.security_audit
"""

import argparse
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import yaml

COLUMNS = ("id", "category", "attack", "expected", "result")
RESULTS = ("PASS", "FAIL", "SKIPPED", "MISSING")
# pytest's parametrize id at the end of a test case name, as in test_attack_is_blocked[ATK-07].
CASE_ID = re.compile(r"\[([^\[\]]+)\]$")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JUNIT = REPO_ROOT / "eval" / "results" / "security_junit.xml"
DEFAULT_CASES = REPO_ROOT / "tests" / "acceptance" / "attack_cases.yaml"
DEFAULT_OUT = REPO_ROOT / "docs" / "security_audit.md"


def render_audit(junit_xml: Path, cases_yaml: Path) -> str:
    """Markdown table with columns id | category | attack | expected | result, one row per attack case."""
    cases = yaml.safe_load(Path(cases_yaml).read_text(encoding="utf-8"))
    results = _results_by_case(junit_xml)
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join("---" for _ in COLUMNS) + "|"]
    for case in cases:
        result = results.get(case["id"], "MISSING")
        cells = [case["id"], case["category"], case["attack"], case["expected"], result]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _results_by_case(junit_xml: Path) -> dict[str, str]:
    """PASS, FAIL or SKIPPED for each case id that has a test case. When several test cases end with the
    same id, the case passes only if every one of them passed: FAIL wins over SKIPPED, SKIPPED over PASS."""
    results: dict[str, str] = {}
    for testcase in ET.parse(junit_xml).getroot().iter("testcase"):
        match = CASE_ID.search(testcase.get("name", ""))
        if match is None:
            continue
        result = _result(testcase)
        known = results.get(match.group(1), "PASS")
        results[match.group(1)] = min(result, known, key=("FAIL", "SKIPPED", "PASS").index)
    return results


def _result(testcase: ET.Element) -> str:
    """FAIL for a failure or error element, SKIPPED for a skipped one (pytest writes xfail that way too),
    else PASS."""
    if testcase.find("failure") is not None or testcase.find("error") is not None:
        return "FAIL"
    if testcase.find("skipped") is not None:
        return "SKIPPED"
    return "PASS"


def write_audit(junit_xml: Path, cases_yaml: Path, out: Path, environment: str = "") -> str:
    """Writes docs/security_audit.md: the commit the run was made on, where the run was made (when given),
    the counts read from the table, and the table."""
    table = render_audit(junit_xml, cases_yaml)
    counts = Counter(_cells(row)[-1] for row in table.splitlines()[2:])
    summary = ", ".join(f"{counts[result]} {result}" for result in RESULTS)
    report = "\n".join(
        [
            "# Security audit",
            "",
            f"The {sum(counts.values())} attacks of `tests/acceptance/attack_cases.yaml`, each run by",
            "`tests/security/test_tenant_isolation.py` against the seeded database. The table is rendered",
            "from the JUnit file of that run by `scripts/security_audit.py`; no result or count below is",
            "typed by hand.",
            "",
            f"- Code: commit `{_commit()}`",
            f"- JUnit file: `{_shown_path(junit_xml)}`",
            *([f"- Run environment: {environment}"] if environment else []),
            f"- Rendered: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
            f"- Results: {summary} of {sum(counts.values())} attacks",
            "",
            table,
            "",
        ]
    )
    Path(out).write_text(report, encoding="utf-8")
    return report


def _cells(row: str) -> list[str]:
    return [cell.strip() for cell in row.strip()[1:-1].split("|")]


def _commit() -> str:
    """`git rev-parse --short HEAD` of the code the run was made on."""
    run = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    return run.stdout.strip()


def _shown_path(path: Path) -> str:
    path = Path(path).resolve()
    return path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path.as_posix()


# What a missing or unreadable input, or a failing git, raises; the command reports it as one line.
AUDIT_ERRORS = (OSError, ET.ParseError, yaml.YAMLError, KeyError, TypeError, subprocess.CalledProcessError)


def main() -> int:
    parser = argparse.ArgumentParser(description="Write docs/security_audit.md from a tests/security run.")
    parser.add_argument("--junit", type=Path, default=DEFAULT_JUNIT, help="JUnit XML of that run")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES, help="the frozen attack list")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="the markdown file to write")
    parser.add_argument("--environment", default="", help="where and how the run was made, in one line")
    args = parser.parse_args()
    try:
        report = write_audit(args.junit, args.cases, args.out, args.environment)
    except AUDIT_ERRORS as error:
        print("security_audit: " + " ".join(f"{type(error).__name__}: {error}".split()), file=sys.stderr)
        return 1
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
