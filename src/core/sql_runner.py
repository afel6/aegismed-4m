"""The SQL runner: guarded text only, read-only, under row-level security, stopped after a statement timeout.

The database URL decides the role. In the service it is `aegis_app`, which may only SELECT and which row-level
security keeps to the tenant set for the transaction (`src/data/schema.sql`).
"""

from contextlib import closing
from decimal import Decimal
from typing import Any

import psycopg
from psycopg.rows import dict_row

from src.core.errors import UnsafeSQLError
from src.core.ports import RunSQL
from src.core.rows import CONNECT_TIMEOUT_S
from src.core.safe_sql import guard_sql
from src.core.schemas import SQLResult, TenantContext, TenantID

STATEMENT_TIMEOUT_MS = 5000

_TIMED_OUT = "The query took too long and was stopped."


def make_run_sql(database_url: str) -> RunSQL:
    """The `RunSQL` that runs each statement on a connection of its own.

    The guard's refusal and a statement timeout are `UnsafeSQLError`; every other database error propagates.
    """

    def run_sql(ctx: TenantContext, sql: str) -> SQLResult:
        text = guard_sql(sql, ctx.tenant_id)
        return SQLResult(sql_executed=text, rows=_rows(database_url, ctx.tenant_id, text))

    return run_sql


def _rows(database_url: str, tenant_id: TenantID, text: str) -> list[dict[str, Any]]:
    try:
        # Closed without a commit: the transaction only reads.
        with closing(psycopg.connect(database_url, connect_timeout=CONNECT_TIMEOUT_S)) as conn:
            conn.read_only = True
            cursor = conn.cursor(row_factory=dict_row)
            cursor.execute("SELECT set_config('app.current_tenant', %s, true)", (tenant_id,))
            cursor.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
            # No parameters, so a % is sent as written. Prepared, so Postgres refuses a second statement.
            cursor.execute(text, prepare=True)
            rows = cursor.fetchall()
    except psycopg.errors.QueryCanceled:
        raise UnsafeSQLError(_TIMED_OUT) from None
    return [{name: _plain(value) for name, value in row.items()} for row in rows]


def _plain(value: Any) -> Any:
    return float(value) if isinstance(value, Decimal) else value
