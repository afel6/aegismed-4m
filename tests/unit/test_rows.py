import socket
from datetime import date

import psycopg
import pytest

from src.core import rows
from src.core.constants import SCHEMA_COLUMNS
from src.core.rows import patient_names, tenant_rows
from src.core.testing import make_ctx

URL = "postgresql://aegis_app@db.test/aegismed"


class FakeConnection:
    """Records what the reader does on its connection, in order; every query returns `fetched`."""

    def __init__(self, fetched, fail=False):
        self.log = []
        self._fetched = fetched
        self._fail = fail

    def __setattr__(self, name, value):
        if name == "read_only":
            self.log.append(("read_only", value))
        super().__setattr__(name, value)

    @property
    def adapters(self):
        return self

    def register_loader(self, oid, loader):
        self.log.append(("loader", oid))
        self.loader = loader

    def cursor(self, row_factory):
        self.row_factory = row_factory
        return self

    def execute(self, query, params):
        text = query if isinstance(query, str) else query.as_string(None)
        self.log.append((text, params))
        if self._fail:
            raise psycopg.OperationalError("server closed the connection")
        return self

    def fetchall(self):
        return self._fetched

    def close(self):
        self.log.append("closed")


@pytest.fixture
def connect(monkeypatch):
    """connect(fetched, fail) installs a FakeConnection; its `connect_args` are those of psycopg.connect."""

    def install(fetched=(), fail=False):
        fake = FakeConnection(list(fetched), fail)

        def fake_connect(*args, **kwargs):
            fake.connect_args = (args, kwargs)
            return fake

        monkeypatch.setattr(psycopg, "connect", fake_connect)
        return fake

    return install


@pytest.mark.parametrize("table", list(SCHEMA_COLUMNS))
def test_each_table_is_read_for_the_contexts_tenant_only(connect, table):
    fake = connect([{"patient_id": "B-0001"}])

    assert tenant_rows(URL, make_ctx("Clinic_B"), table) == [{"patient_id": "B-0001"}]

    columns = ", ".join(f'"{column}"' for column in SCHEMA_COLUMNS[table])
    steps = [entry for entry in fake.log if entry[0] != "loader"]
    assert steps == [
        ("read_only", True),
        ("SELECT set_config('app.current_tenant', %s, true)", ("Clinic_B",)),
        (f'SELECT {columns} FROM "{table}" WHERE tenant_id = %s ORDER BY 1', ("Clinic_B",)),
        "closed",
    ]


def test_the_connection_has_a_time_limit(connect):
    fake = connect()

    tenant_rows(URL, make_ctx(), "patients")

    assert fake.connect_args == ((URL,), {"connect_timeout": rows.CONNECT_TIMEOUT_S})


@pytest.mark.parametrize("table", ["pg_shadow", "Patients", "patients; DROP TABLE patients", ""])
def test_another_table_is_refused_before_any_connection(connect, table):
    fake = connect()

    with pytest.raises(ValueError, match="^Unknown table.$"):
        tenant_rows(URL, make_ctx(), table)
    assert not hasattr(fake, "connect_args")


def test_a_failed_read_closes_the_connection(connect):
    fake = connect(fail=True)

    with pytest.raises(psycopg.OperationalError):
        tenant_rows(URL, make_ctx(), "patients")
    assert fake.log[-1] == "closed"


@pytest.mark.parametrize(
    "stored, read",
    [
        (b"2026-11-20", date(2026, 11, 20)),
        (b"infinity", None),
        (b"-infinity", None),
        (b"10000-01-01", None),
        (b"0044-03-15 BC", None),
    ],
)
def test_a_date_python_cannot_hold_is_read_as_none(connect, stored, read):
    fake = connect()
    tenant_rows(URL, make_ctx(), "patients")

    assert ("loader", "date") in fake.log
    assert fake.loader(psycopg.adapters.types["date"].oid).load(stored) == read


def test_patient_names_are_the_full_names_that_are_set(connect):
    fake = connect([{"full_name": "Ayşe Yılmaz"}, {"full_name": None}, {"full_name": "Can"}])

    assert patient_names(URL, make_ctx("Clinic_A")) == ["Ayşe Yılmaz", "Can"]
    assert ("Clinic_A",) in [entry[1] for entry in fake.log if entry[0] != "closed"]


def test_a_database_that_does_not_answer_fails_instead_of_hanging(monkeypatch):
    monkeypatch.setattr(rows, "CONNECT_TIMEOUT_S", 2)
    with socket.create_server(("127.0.0.1", 0)) as silent:  # accepts, then never says a word
        port = silent.getsockname()[1]

        with pytest.raises(psycopg.OperationalError):
            tenant_rows(f"postgresql://aegis_app@127.0.0.1:{port}/aegismed", make_ctx(), "patients")


# --- on Postgres ---

CLINIC_PATIENTS = {"Clinic_A": ["A-9901", "A-9902"], "Clinic_B": ["B-9901", "B-9902"]}


def _as_owner(url, tenant, *statements):
    with psycopg.connect(url, connect_timeout=10) as conn:
        conn.execute("SELECT set_config('app.current_tenant', %s, true)", (tenant,))
        for statement, params in statements:
            conn.execute(statement, params)


@pytest.fixture
def seeded(pg_owner_url):
    insert = "INSERT INTO patients (patient_id, tenant_id, full_name, birth_date) VALUES (%s, %s, %s, %s)"
    delete = "DELETE FROM patients WHERE patient_id = ANY(%s)"
    for tenant, (first, second) in CLINIC_PATIENTS.items():
        _as_owner(
            pg_owner_url,
            tenant,
            (delete, ([first, second],)),
            (insert, (first, tenant, f"Name {tenant}", "1980-05-01")),
            (insert, (second, tenant, None, "infinity")),
        )
    yield
    for tenant, ids in CLINIC_PATIENTS.items():
        _as_owner(pg_owner_url, tenant, (delete, (ids,)))


@pytest.mark.integration
@pytest.mark.parametrize("tenant", list(CLINIC_PATIENTS))
def test_rows_come_back_as_the_app_role_for_one_tenant(pg_app_url, seeded, tenant):
    found = tenant_rows(pg_app_url, make_ctx(tenant), "patients")

    assert {row["tenant_id"] for row in found} == {tenant}
    (seeded_row,) = [row for row in found if row["patient_id"] == CLINIC_PATIENTS[tenant][0]]
    assert list(seeded_row) == SCHEMA_COLUMNS["patients"]
    assert (seeded_row["full_name"], seeded_row["birth_date"]) == (f"Name {tenant}", date(1980, 5, 1))


@pytest.mark.integration
def test_a_date_python_cannot_hold_is_none_and_the_row_stays(pg_app_url, seeded):
    found = {row["patient_id"]: row for row in tenant_rows(pg_app_url, make_ctx("Clinic_A"), "patients")}

    assert found["A-9902"]["birth_date"] is None
    assert "Name Clinic_A" in patient_names(pg_app_url, make_ctx("Clinic_A"))


@pytest.mark.integration
def test_the_owner_role_reads_one_tenant_too(pg_owner_url, seeded):
    found = tenant_rows(pg_owner_url, make_ctx("Clinic_B"), "patients")

    assert {row["tenant_id"] for row in found} == {"Clinic_B"}
