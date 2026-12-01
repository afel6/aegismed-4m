"""Shared test setup: pending member flags, the integration switch and common fixtures.

A test marked ``member("M<n>")`` is a strict xfail while the file ``tests/acceptance/pending/M<n>`` exists:
it must fail until that member's task is done, and once it passes the run fails (XPASS strict) until the
member deletes the flag. A test marked ``integration`` is skipped unless POSTGRES_URL was set when this file
loaded, before any test module imported code that could remove it.

Nothing may hide an acceptance test: a module under ``tests/acceptance/`` whose collection is skipped (say a
module it imports calls ``pytest.skip`` at import) or that collects no test (say code it imports sets its
``__test__`` to False) fails the run, and so does a member test there whose flag is gone and that is skipped
or xfailed for any reason but the integration switch above.
"""

import os
from pathlib import Path

import pytest

from src.core.testing import FakeLLM, HashEmbedder, make_ctx

ACCEPTANCE = Path(__file__).parent / "acceptance"
PENDING = ACCEPTANCE / "pending"
INTEGRATION_SKIP = "set POSTGRES_URL to run"
POSTGRES_URL = os.environ.get("POSTGRES_URL")


def pytest_collection_modifyitems(config, items):
    for item in items:
        m = item.get_closest_marker("member")
        if m and (PENDING / m.args[0]).exists():
            item.add_marker(pytest.mark.xfail(strict=True, reason=f"{m.args[0]} task pending"))
        if item.get_closest_marker("integration") and not POSTGRES_URL:
            item.add_marker(pytest.mark.skip(reason=INTEGRATION_SKIP))


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_make_collect_report(collector):
    """A skipped collection under tests/acceptance/, or a test module there that collects no test, becomes a
    collection error naming it. Under ``--lf`` pytest reports each module it passes over as collected with no
    test, so that run keeps them."""
    report = yield
    if not collector.path.is_relative_to(ACCEPTANCE):
        return report
    if report.skipped:
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
        problem = f"its collection was skipped ({reason})"
    elif (
        report.passed
        and isinstance(collector, pytest.Module)
        and not report.result
        and not collector.config.getoption("lf", False)
    ):
        problem = "it collected no test"
    else:
        return report
    message = f"{report.nodeid}: {problem}; an acceptance module must be collected"
    return pytest.CollectReport(report.nodeid, "failed", message, [])


def _is_integration_skip(item, call):
    """True for the skip this file adds to an integration test while POSTGRES_URL is not set."""
    error = call.excinfo.value if call.excinfo else None
    return (
        isinstance(error, pytest.skip.Exception)
        and error.msg == INTEGRATION_SKIP
        and item.get_closest_marker("integration") is not None
        and not POSTGRES_URL
    )


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    """A skipped or xfailed member test under tests/acceptance/ whose flag is gone fails, except for the
    integration skip."""
    report = yield
    member = item.get_closest_marker("member")
    if not (report.skipped and member and item.path.is_relative_to(ACCEPTANCE)):
        return report
    flag = PENDING / member.args[0]
    if flag.exists() or _is_integration_skip(item, call):
        return report
    outcome = "xfailed" if hasattr(report, "wasxfail") else "skipped"
    reason = getattr(call.excinfo.value, "msg", None) if call.excinfo else None
    message = (
        f"{item.nodeid} was {outcome} ({reason or 'no reason given'}) with no tests/acceptance/pending/"
        f"{member.args[0]}: an acceptance test of a finished task must pass or fail"
    )
    return pytest.TestReport(
        report.nodeid,
        report.location,
        report.keywords,
        "failed",
        message,
        report.when,
        report.sections,
        report.duration,
        report.start,
        report.stop,
        report.user_properties,
    )


@pytest.fixture
def pg_owner_url():
    """URL of aegis_owner: owns the tables, still bound by row-level security."""
    return os.environ["POSTGRES_OWNER_URL"]


@pytest.fixture
def pg_app_url():
    """URL of aegis_app: SELECT only, bound by row-level security."""
    return os.environ["POSTGRES_URL"]


@pytest.fixture
def ctx_a():
    return make_ctx("Clinic_A")


@pytest.fixture
def ctx_b():
    return make_ctx("Clinic_B")


@pytest.fixture
def fake_llm():
    """Factory: ``fake_llm(["reply", ...])`` returns a new FakeLLM answering with those replies in order."""
    return FakeLLM


@pytest.fixture
def hash_embedder():
    return HashEmbedder()
