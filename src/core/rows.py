"""Reads the clinical tables for one clinic at a time, as the app role under row-level security."""

from contextlib import closing
from datetime import date
from typing import Any

import psycopg
from psycopg import sql
from psycopg.abc import Buffer
from psycopg.rows import dict_row
from psycopg.types.datetime import DateLoader

from src.core.constants import SCHEMA_COLUMNS
from src.core.schemas import TenantContext

# A stopped database fails after this many seconds instead of hanging the request.
CONNECT_TIMEOUT_S = 5


class _DateLoader(DateLoader):
    """Postgres also stores dates Python has none for (infinity, year 10000, BC): those are read as None."""

    def load(self, data: Buffer) -> date | None:
        try:
            return super().load(data)
        except psycopg.DataError:
            return None


def tenant_rows(url: str, ctx: TenantContext, table: str) -> list[dict[str, Any]]:
    """The rows of one table of SCHEMA_COLUMNS that belong to the context's tenant, by primary key.

    The url's role decides what row-level security shows; the statement asks for the own tenant as well.
    A date Python cannot hold is None.
    """
    if table not in SCHEMA_COLUMNS:
        raise ValueError("Unknown table.")
    columns = sql.SQL(", ").join(map(sql.Identifier, SCHEMA_COLUMNS[table]))
    query = sql.SQL("SELECT {} FROM {} WHERE tenant_id = %s ORDER BY 1").format(
        columns, sql.Identifier(table)
    )
    # Closed without a commit: the transaction only reads.
    with closing(psycopg.connect(url, connect_timeout=CONNECT_TIMEOUT_S)) as conn:
        conn.read_only = True
        conn.adapters.register_loader("date", _DateLoader)
        cursor = conn.cursor(row_factory=dict_row)
        cursor.execute("SELECT set_config('app.current_tenant', %s, true)", (ctx.tenant_id,))
        cursor.execute(query, (ctx.tenant_id,))
        return cursor.fetchall()


def patient_names(url: str, ctx: TenantContext) -> list[str]:
    """The full names of the tenant's own patients."""
    return [row["full_name"] for row in tenant_rows(url, ctx, "patients") if row["full_name"]]
