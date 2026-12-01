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


SKIP_AT_IMPORT = 'import pytest\n\npytest.skip("later", allow_module_level=True)\n'

ACCEPTANCE_TEST = """
import pytest

@pytest.mark.member("M3")
{marker}
def test_member_task():
    {body}
"""


def _write(pytester, path, text):
    (pytester.path / path).parent.mkdir(parents=True, exist_ok=True)
    (pytester.path / path).write_text(text, encoding="utf-8")


def test_skipped_collection_of_an_acceptance_module_fails_naming_it(harness):
    """A member's module that skips while the acceptance test imports it cannot hide that test module; a
    module elsewhere may still skip at import."""
    test_module = "import m3_stub  # noqa: F401\n\n\ndef test_answer():\n    pass\n"
    _write(harness, "acceptance/m3_stub.py", SKIP_AT_IMPORT)
    _write(harness, "acceptance/test_m3_task.py", test_module)
    _write(harness, "unit/test_optional.py", SKIP_AT_IMPORT)

    result = harness.runpytest()

    assert result.ret != 0
    result.assert_outcomes(errors=1, skipped=1)
    result.stdout.fnmatch_lines(["*acceptance/test_m3_task.py*collection was skipped*later*"])


def test_acceptance_module_that_collects_no_test_fails_naming_it(harness):
    """Member code can set ``__test__ = False`` in the acceptance module that imports it, so that module
    collects no test: the run fails. A module elsewhere and the pending folder may still collect nothing."""
    hidden = "__test__ = False\n\n\ndef test_answer():\n    pass\n"
    _add_flag(harness, "M2")
    _write(harness, "acceptance/test_m3_task.py", hidden)
    _write(harness, "unit/test_hidden.py", hidden)
    _write(harness, "unit/test_visible.py", "def test_visible():\n    pass\n")

    result = harness.runpytest()

    assert result.ret != 0
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*acceptance/test_m3_task.py*collected no test*"])


def test_last_failed_run_passes_over_acceptance_modules_without_failing(harness):
    """`pytest --lf` reports each file with no earlier failure as collected with no test; that hides
    nothing."""
    _write(harness, "acceptance/test_m3_task.py", "def test_answer():\n    pass\n")
    _write(harness, "unit/test_broken.py", "def test_broken():\n    assert False\n")
    harness.runpytest().assert_outcomes(passed=1, failed=1)

    result = harness.runpytest("--lf")

    result.assert_outcomes(failed=1)


@pytest.mark.parametrize(
    ("marker", "body", "postgres_url", "outcome"),
    [
        ("", 'pytest.skip("later")', None, "failed"),
        ("", 'pytest.skip("set POSTGRES_URL to run")', None, "failed"),
        ("@pytest.mark.integration", 'pytest.skip("set POSTGRES_URL to run")', "postgresql://db", "failed"),
        ("", 'pytest.xfail("later")', None, "failed"),
        ('@pytest.mark.skip(reason="later")', "pass", None, "errors"),
        ('@pytest.mark.integration\n@pytest.mark.skip(reason="later")', "pass", None, "errors"),
    ],
    ids=[
        "skip",
        "integration-reason-on-plain-test",
        "integration-reason-with-postgres",
        "xfail",
        "skip-marker",
        "skip-marker-on-integration-test",
    ],
)
def test_member_test_skipped_without_its_flag_fails(
    harness, monkeypatch, marker, body, postgres_url, outcome
):
    """Once the member's flag is deleted, a skip of their acceptance test would hide a failure: it fails."""
    if postgres_url is None:
        monkeypatch.delenv("POSTGRES_URL", raising=False)
    else:
        monkeypatch.setenv("POSTGRES_URL", postgres_url)
    _add_flag(harness, "M2")
    _write(harness, "acceptance/test_m3_task.py", ACCEPTANCE_TEST.format(marker=marker, body=body))

    result = harness.runpytest()

    assert result.ret != 0
    result.assert_outcomes(**{outcome: 1})
    result.stdout.fnmatch_lines(["*test_member_task was *ed (*) with no tests/acceptance/pending/M3*"])


POP_POSTGRES_URL_AT_IMPORT = 'import os\n\nos.environ.pop("POSTGRES_URL", None)\n'


@pytest.mark.parametrize(
    "body",
    ['raise AssertionError("ran against the database")', 'pytest.skip("set POSTGRES_URL to run")'],
    ids=["test-body-fails", "skips-with-the-integration-reason"],
)
def test_member_code_removing_postgres_url_cannot_skip_the_integration_test(harness, monkeypatch, body):
    """The conftest reads POSTGRES_URL once, when it loads: member code that removes it at import cannot turn
    a finished member's integration test into the allowed skip."""
    monkeypatch.setenv("POSTGRES_URL", "postgresql://127.0.0.1:1/none")
    _add_flag(harness, "M2")
    _write(harness, "acceptance/m3_stub.py", POP_POSTGRES_URL_AT_IMPORT)
    test_module = ACCEPTANCE_TEST.format(marker="@pytest.mark.integration", body=body)
    _write(harness, "acceptance/test_m3_task.py", "import m3_stub  # noqa: F401\n" + test_module)

    result = harness.runpytest()

    assert result.ret != 0
    result.assert_outcomes(failed=1)


@pytest.mark.parametrize(
    ("folder", "flag", "marker", "body"),
    [
        ("acceptance", None, "@pytest.mark.integration", "pass"),
        ("acceptance", "M3", "", 'pytest.skip("later")'),
        ("unit", None, "", 'pytest.skip("later")'),
    ],
    ids=["integration-without-postgres", "flag-present", "outside-acceptance"],
)
def test_member_test_may_still_skip(harness, monkeypatch, folder, flag, marker, body):
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    if flag:
        _add_flag(harness, flag)
    _write(harness, f"{folder}/test_m3_task.py", ACCEPTANCE_TEST.format(marker=marker, body=body))

    result = harness.runpytest()

    assert result.ret == 0
    result.assert_outcomes(skipped=1)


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
