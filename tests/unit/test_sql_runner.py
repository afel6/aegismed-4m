"""The SQL runner sends the guarded text read-only, for the caller's tenant, with a statement timeout."""

from datetime import date
from decimal import Decimal

import psycopg
import pytest
from psycopg.rows import dict_row

from src.core import sql_runner
from src.core.errors import UnsafeSQLError
from src.core.safe_sql import guard_sql
from src.core.sql_runner import make_run_sql

DATABASE_URL = "postgresql://aegis_app@db.invalid/aegismed"
# The % must reach Postgres as written.
SQL = "SELECT patient_id FROM patients WHERE patient_id LIKE '%-9998'"
SET_TENANT = "SELECT set_config('app.current_tenant', %s, true)"
SET_TIMEOUT = "SET LOCAL statement_timeout = 5000"
STEPS = ("read_only", "tenant", "timeout", "guarded", "fetch")


class FakeConnection:
    """Stands in for a psycopg connection and its cursor: records in `sent` what it is given, in order.

    It raises `error` at the step named `fail_at`, one of STEPS.
    """

    def __init__(self, rows=(), error=None, fail_at="guarded"):
        self.sent = []
        self.closed = False
        self._rows = rows
        self._errors = {fail_at: error} if error else {}
        self._row_factory = None

    def _step(self, name):
        if name in self._errors:
            raise self._errors[name]

    @property
    def read_only(self):
        return ("read_only", True) in self.sent

    @read_only.setter
    def read_only(self, value):
        assert not self.sent, "psycopg refuses this once the transaction has begun"
        self.sent.append(("read_only", value))
        self._step("read_only")

    def cursor(self, *, row_factory=None):
        self._row_factory = row_factory
        return self

    def execute(self, query, *params, prepare=None):
        self.sent.append((query, *params, *([{"prepare": prepare}] if prepare is not None else [])))
        self._step({SET_TENANT: "tenant", SET_TIMEOUT: "timeout"}.get(query, "guarded"))
        return self

    def fetchall(self):
        self._step("fetch")
        if self._row_factory is dict_row:
            return [dict(row) for row in self._rows]
        return [tuple(row.values()) for row in self._rows]

    def close(self):
        self.closed = True


@pytest.fixture
def connects(monkeypatch):
    """The arguments of every psycopg.connect call; `connects.use(...)` names the connections it returns."""

    class Connects(list):
        def use(self, *connections):
            waiting = list(connections)

            def connect(*args, **kwargs):
                self.append((args, kwargs))
                connection = waiting.pop(0)
                if isinstance(connection, Exception):
                    raise connection
                return connection

            monkeypatch.setattr(psycopg, "connect", connect)
            return connections[0]

    calls = Connects()
    calls.use(AssertionError("a connection was opened"))
    return calls


def test_a_refusal_opens_no_connection(connects, ctx_a):
    with pytest.raises(UnsafeSQLError):
        make_run_sql(DATABASE_URL)(ctx_a, "DELETE FROM patients")

    assert connects == []


def test_every_call_opens_and_closes_its_own_connection(connects, ctx_a, ctx_b):
    first, second = FakeConnection(), FakeConnection()
    connects.use(first, second)
    run_sql = make_run_sql(DATABASE_URL)

    run_sql(ctx_a, SQL)
    assert connects == [((DATABASE_URL,), {"connect_timeout": 5})]
    assert first.closed

    run_sql(ctx_b, SQL)
    assert connects == [((DATABASE_URL,), {"connect_timeout": 5})] * 2
    assert second.closed


@pytest.mark.parametrize("ctx_name", ["ctx_a", "ctx_b"])
def test_sends_read_only_tenant_timeout_then_the_guarded_text_prepared(connects, ctx_name, request):
    ctx = request.getfixturevalue(ctx_name)
    connection = connects.use(FakeConnection())

    make_run_sql(DATABASE_URL)(ctx, SQL)

    assert sql_runner.STATEMENT_TIMEOUT_MS == 5000
    assert connection.sent == [
        ("read_only", True),
        (SET_TENANT, (ctx.tenant_id,)),
        (SET_TIMEOUT,),
        (guard_sql(SQL, ctx.tenant_id), {"prepare": True}),
    ]


def test_returns_the_guarded_text_and_one_dict_per_row(connects, ctx_a):
    rows = [{"patient_id": "A-9998"}, {"patient_id": "A-9999"}]
    connects.use(FakeConnection(rows))

    result = make_run_sql(DATABASE_URL)(ctx_a, SQL)

    assert result.sql_executed == guard_sql(SQL, "Clinic_A")
    assert result.rows == rows


def test_only_decimals_change_and_become_floats(connects, ctx_a):
    others = {"count": 3, "real": 2.5, "day": date(2026, 1, 2), "text": "1.5", "flag": True, "none": None}
    row = {"n": Decimal("1.5"), **others}
    connects.use(FakeConnection([row, {"n": Decimal("NaN")}]))

    first, second = make_run_sql(DATABASE_URL)(ctx_a, SQL).rows

    assert first == {"n": 1.5, **others}
    assert [type(value) for value in first.values()] == [float, int, float, date, str, bool, type(None)]
    assert type(second["n"]) is float


def test_a_statement_timeout_is_a_refusal_that_says_nothing_of_the_statement(connects, ctx_a):
    connection = connects.use(FakeConnection(error=psycopg.errors.QueryCanceled(f"canceled: {SQL}")))

    with pytest.raises(UnsafeSQLError) as refused:
        make_run_sql(DATABASE_URL)(ctx_a, SQL)

    assert str(refused.value) == "The query took too long and was stopped."
    assert refused.value.__cause__ is None
    assert refused.value.__suppress_context__
    assert connection.closed


# AdminShutdown is an OperationalError, as QueryCanceled is.
@pytest.mark.parametrize("error_class", [psycopg.errors.DivisionByZero, psycopg.errors.AdminShutdown])
@pytest.mark.parametrize("step", STEPS)
def test_any_other_error_propagates_and_the_connection_is_closed(connects, ctx_a, step, error_class):
    error = error_class("database error")
    connection = connects.use(FakeConnection(error=error, fail_at=step))

    with pytest.raises(psycopg.Error) as raised:
        make_run_sql(DATABASE_URL)(ctx_a, SQL)

    assert raised.value is error
    assert connection.closed


def test_a_failed_connection_propagates_unchanged(connects, ctx_a):
    error = connects.use(psycopg.OperationalError("connection refused"))

    with pytest.raises(psycopg.OperationalError) as raised:
        make_run_sql(DATABASE_URL)(ctx_a, SQL)

    assert raised.value is error
