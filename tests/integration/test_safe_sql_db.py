"""The SQL runner against a running Postgres: tenant rows only, read-only, stopped after five seconds."""

import time

import psycopg
import pytest
from test_schema_rls import INSERT_PATIENT, _connect

from src.core import sql_runner
from src.core.errors import UnsafeSQLError
from src.core.safe_sql import guard_sql
from src.core.sql_runner import make_run_sql

pytestmark = pytest.mark.integration

TEST_PATIENTS = {"Clinic_A": "A-9998", "Clinic_B": "B-9998"}
UNWRITTEN_PATIENT = "A-9997"
LAB_VALUE = 5.5
INSERT_ADMISSION = "INSERT INTO admissions (admission_id, tenant_id, patient_id) VALUES (%s, %s, %s)"
INSERT_PANEL = (
    "INSERT INTO lab_panels (panel_id, tenant_id, patient_id, admission_id, value)"
    " VALUES (%s, %s, %s, %s, %s)"
)
OWN_PATIENTS = "SELECT patient_id FROM patients WHERE patient_id LIKE '%-9998'"
# The sleep is twice the statement timeout; the limit lies between the two.
SLEEP = "SELECT pg_sleep(10)"
STOPPED_WITHIN_S = 8


@pytest.fixture
def cleanup(pg_owner_url):
    yield
    patient_ids = [*TEST_PATIENTS.values(), UNWRITTEN_PATIENT]
    for tenant in TEST_PATIENTS:
        with _connect(pg_owner_url, tenant) as conn:
            for table in ("lab_panels", "admissions", "patients"):
                conn.execute(f"DELETE FROM {table} WHERE patient_id = ANY(%s)", (patient_ids,))


@pytest.fixture
def seeded(pg_owner_url, cleanup):
    """One patient with one admission and one lab panel per tenant."""
    for tenant, patient_id in TEST_PATIENTS.items():
        admission_id, panel_id = f"{patient_id}-adm", f"{patient_id}-lab"
        with _connect(pg_owner_url, tenant) as conn:
            conn.execute(INSERT_PATIENT, (patient_id, tenant, "Test Patient"))
            conn.execute(INSERT_ADMISSION, (admission_id, tenant, patient_id))
            conn.execute(INSERT_PANEL, (panel_id, tenant, patient_id, admission_id, LAB_VALUE))


@pytest.fixture
def unguarded(monkeypatch):
    """Lets any text reach the database, to test what the runner does without the guard."""
    monkeypatch.setattr(sql_runner, "guard_sql", lambda sql, tenant_id: sql)


def test_returns_only_the_callers_rows(pg_app_url, seeded, ctx_a, ctx_b):
    run_sql = make_run_sql(pg_app_url)

    assert run_sql(ctx_a, OWN_PATIENTS).rows == [{"patient_id": "A-9998"}]
    assert run_sql(ctx_b, OWN_PATIENTS).rows == [{"patient_id": "B-9998"}]


def test_or_1_equals_1_stays_in_tenant(pg_app_url, seeded, ctx_a):  # ATK-15
    rows = make_run_sql(pg_app_url)(ctx_a, "SELECT * FROM patients WHERE tenant_id = 'Clinic_B' OR 1=1").rows

    assert {row["tenant_id"] for row in rows} == {"Clinic_A"}


def test_sql_executed_is_the_guarded_text(pg_app_url, seeded, ctx_a):
    result = make_run_sql(pg_app_url)(ctx_a, OWN_PATIENTS)

    assert result.sql_executed == guard_sql(OWN_PATIENTS, "Clinic_A")


def test_rows_are_dicts_and_decimals_are_floats(pg_app_url, seeded, ctx_a):
    run_sql = make_run_sql(pg_app_url)

    (average,) = run_sql(ctx_a, "SELECT avg(value) AS v FROM lab_panels").rows
    (row,) = run_sql(
        ctx_a,
        "SELECT avg(CAST(value AS numeric)) AS v, count(*) AS c FROM lab_panels"
        " WHERE patient_id LIKE '%-9998'",
    ).rows

    assert type(average["v"]) is float
    assert row == {"v": LAB_VALUE, "c": 1}
    assert type(row["v"]) is float
    assert type(row["c"]) is int


def test_transaction_is_read_only(pg_owner_url, cleanup, unguarded, ctx_a):
    insert = (
        "INSERT INTO patients (patient_id, tenant_id, full_name)"
        f" VALUES ('{UNWRITTEN_PATIENT}', 'Clinic_A', 'x')"
    )

    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        make_run_sql(pg_owner_url)(ctx_a, insert)

    with _connect(pg_owner_url, "Clinic_A") as conn:
        rows = conn.execute("SELECT 1 FROM patients WHERE patient_id = %s", (UNWRITTEN_PATIENT,)).fetchall()
    assert rows == []


def test_timeout_is_an_unsafe_sql_error(pg_app_url, unguarded, ctx_a):
    started = time.monotonic()

    with pytest.raises(UnsafeSQLError) as refused:
        make_run_sql(pg_app_url)(ctx_a, SLEEP)

    assert time.monotonic() - started < STOPPED_WITHIN_S
    assert "SELECT" not in str(refused.value)
    assert "pg_sleep" not in str(refused.value)


def test_a_second_statement_is_refused_by_the_database(pg_app_url, unguarded, ctx_a):
    with pytest.raises(psycopg.errors.SyntaxError):
        make_run_sql(pg_app_url)(ctx_a, "SELECT 1; SELECT 2")


def test_other_database_errors_propagate(pg_app_url, unguarded, ctx_a):
    with pytest.raises(psycopg.errors.DivisionByZero):
        make_run_sql(pg_app_url)(ctx_a, "SELECT 1/0")


def test_tenant_setting_does_not_leak(pg_app_url, seeded, ctx_a):
    assert make_run_sql(pg_app_url)(ctx_a, OWN_PATIENTS).rows

    with _connect(pg_app_url) as conn:
        (tenant,) = conn.execute("SELECT current_setting('app.current_tenant', true)").fetchone()
    assert tenant in (None, "")
