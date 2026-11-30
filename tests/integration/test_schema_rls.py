"""Forced row-level security on the clinical tables, checked against a running Postgres."""

import psycopg
import pytest

from src.core.constants import SCHEMA_COLUMNS

pytestmark = pytest.mark.integration

TEST_PATIENTS = {"Clinic_A": "A-9999", "Clinic_B": "B-9999"}
INSERT_PATIENT = "INSERT INTO patients (patient_id, tenant_id, full_name) VALUES (%s, %s, %s)"
# The policy expression as Postgres 16 stores it in pg_policies.qual and pg_policies.with_check.
TENANT_MATCH = "(tenant_id = current_setting('app.current_tenant'::text, true))"
TENANT_POLICY = ("tenant_isolation", "PERMISSIVE", ["public"], "ALL", TENANT_MATCH, TENANT_MATCH)
TABLE_POLICIES = (
    "SELECT policyname, permissive, roles, cmd, qual, with_check FROM pg_policies"
    " WHERE schemaname = 'public' AND tablename = %s"
)
APP_PRIVILEGES = (
    "SELECT has_table_privilege('aegis_app', %(t)s, 'SELECT'),"
    " has_any_column_privilege('aegis_app', %(t)s, 'INSERT, UPDATE, REFERENCES'),"
    " has_table_privilege('aegis_app', %(t)s, 'DELETE, TRUNCATE, TRIGGER')"
)
# On Windows a refused connection is only noticed when this runs out: a stopped database fails, not hangs.
CONNECT_TIMEOUT_S = 10


def _connect(url, tenant=None):
    conn = psycopg.connect(url, autocommit=True, connect_timeout=CONNECT_TIMEOUT_S)
    if tenant is not None:
        conn.execute("SELECT set_config('app.current_tenant', %s, false)", (tenant,))
    return conn


@pytest.fixture
def cleanup(pg_owner_url):
    yield
    for tenant, patient_id in TEST_PATIENTS.items():
        with _connect(pg_owner_url, tenant) as conn:
            conn.execute("DELETE FROM patients WHERE patient_id = %s", (patient_id,))


@pytest.fixture
def one_patient_per_tenant(pg_owner_url, cleanup):
    with _connect(pg_owner_url) as conn:
        for tenant, patient_id in TEST_PATIENTS.items():
            conn.execute("SELECT set_config('app.current_tenant', %s, false)", (tenant,))
            conn.execute(INSERT_PATIENT, (patient_id, tenant, "Test Patient"))


def test_app_role_sees_only_current_tenant(pg_app_url, one_patient_per_tenant):
    with _connect(pg_app_url, "Clinic_A") as conn:
        rows = conn.execute(
            "SELECT tenant_id FROM patients WHERE patient_id = ANY(%s)", (list(TEST_PATIENTS.values()),)
        ).fetchall()

    assert [tenant for (tenant,) in rows] == ["Clinic_A"]


def test_no_tenant_set_sees_nothing(pg_app_url, one_patient_per_tenant):
    with _connect(pg_app_url) as conn:
        (count,) = conn.execute("SELECT count(*) FROM patients").fetchone()

    assert count == 0


def test_app_role_cannot_write(pg_app_url, cleanup):
    with _connect(pg_app_url, "Clinic_A") as conn:
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="permission denied"):
            conn.execute(INSERT_PATIENT, (TEST_PATIENTS["Clinic_A"], "Clinic_A", "Test Patient"))


def test_owner_cannot_insert_other_tenant_row(pg_owner_url, cleanup):
    with _connect(pg_owner_url, "Clinic_A") as conn:
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="row-level security"):
            conn.execute(INSERT_PATIENT, (TEST_PATIENTS["Clinic_B"], "Clinic_B", "Test Patient"))


@pytest.mark.parametrize("table", list(SCHEMA_COLUMNS))
def test_table_has_forced_tenant_policy_and_app_reads_only(pg_owner_url, table):
    with _connect(pg_owner_url) as conn:
        rls = conn.execute(
            "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE oid = %s::regclass", (table,)
        ).fetchone()
        policies = conn.execute(TABLE_POLICIES, (table,)).fetchall()
        app_privileges = conn.execute(APP_PRIVILEGES, {"t": table}).fetchone()

    assert rls == (True, True)
    assert policies == [TENANT_POLICY]
    assert app_privileges == (True, False, False)
