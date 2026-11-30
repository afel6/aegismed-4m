"""Shared test setup: pending member flags, the integration switch and common fixtures.

A test marked ``member("M<n>")`` is a strict xfail while the file ``tests/acceptance/pending/M<n>`` exists:
it must fail until that member's task is done, and once it passes the run fails (XPASS strict) until the
member deletes the flag. A test marked ``integration`` is skipped unless POSTGRES_URL is set.
"""

import os
from pathlib import Path

import pytest

from src.core.testing import FakeLLM, HashEmbedder, make_ctx


def pytest_collection_modifyitems(config, items):
    pending = Path(__file__).parent / "acceptance" / "pending"
    for item in items:
        m = item.get_closest_marker("member")
        if m and (pending / m.args[0]).exists():
            item.add_marker(pytest.mark.xfail(strict=True, reason=f"{m.args[0]} task pending"))
        if item.get_closest_marker("integration") and not os.environ.get("POSTGRES_URL"):
            item.add_marker(pytest.mark.skip(reason="set POSTGRES_URL to run"))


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
