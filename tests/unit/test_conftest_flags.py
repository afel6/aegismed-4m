"""The shared conftest: pending member flags make strict xfails; integration tests need POSTGRES_URL."""

from pathlib import Path

import pytest

CONFTEST = Path(__file__).resolve().parents[1] / "conftest.py"

MEMBER_TEST = """
import pytest

@pytest.mark.member("M3")
def test_member_task():
    assert {result}
"""


@pytest.fixture
def harness(pytester):
    pytester.makeconftest(CONFTEST.read_text(encoding="utf-8"))
    return pytester


def _add_flag(pytester, member):
    pending = pytester.path / "acceptance" / "pending"
    pending.mkdir(parents=True, exist_ok=True)
    (pending / member).touch()


def test_flag_present_makes_failing_member_test_xfail(harness):
    _add_flag(harness, "M3")
    harness.makepyfile(MEMBER_TEST.format(result="False"))

    result = harness.runpytest("-rx")

    result.assert_outcomes(xfailed=1)
    result.stdout.fnmatch_lines(["*M3 task pending*"])


def test_flag_present_and_test_passes_is_strict_failure(harness):
    _add_flag(harness, "M3")
    harness.makepyfile(MEMBER_TEST.format(result="True"))

    result = harness.runpytest()

    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*XPASS(strict)*M3 task pending*"])


def test_flag_absent_runs_normally(harness):
    _add_flag(harness, "M2")
    harness.makepyfile(MEMBER_TEST.format(result="True"))

    result = harness.runpytest()

    result.assert_outcomes(passed=1)


def test_integration_skipped_without_postgres_url(harness, monkeypatch):
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    harness.makepyfile(
        """
        import pytest

        @pytest.mark.integration
        def test_needs_database():
            raise AssertionError("ran without POSTGRES_URL")
        """
    )

    result = harness.runpytest("-rs")

    result.assert_outcomes(skipped=1)
    result.stdout.fnmatch_lines(["*set POSTGRES_URL to run*"])


def test_fixture_and_build_folders_are_never_collected(pytester):
    """The repository's pytest settings skip tests/fixtures/ and pytest's default folders: a conftest.py there
    cannot deselect tests, and a test file there never runs."""
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    pytester.makepyprojecttoml(pyproject.read_text(encoding="utf-8"))
    hide_all = "def pytest_collection_modifyitems(items):\n    items.clear()\n"
    for folder in ("tests/fixtures/M3", "tests/venv", "tests/build", "tests/.venv"):
        (pytester.path / folder).mkdir(parents=True)
        (pytester.path / folder / "conftest.py").write_text(hide_all)
        (pytester.path / folder / "test_hidden.py").write_text("def test_hidden():\n    assert False\n")
    (pytester.path / "tests" / "test_visible.py").write_text("def test_visible():\n    pass\n")

    result = pytester.runpytest()

    result.assert_outcomes(passed=1)
