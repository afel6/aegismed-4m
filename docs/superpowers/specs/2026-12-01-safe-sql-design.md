# Safe SQL runner (`run_sql`) — design

Approved 2026-12-01. Part of M1's core; the project design is `2026-11-30-aegismed-4m-design.md` (section 7,
"Tenant isolation" and "SQL guard").

## Why

M6's SQL explorer hands the language model's SQL to `run_sql` (`RunSQL = Callable[[TenantContext, str], SQLResult]`,
`src/core/ports.py`). The model's text is untrusted: the runner is the only thing between it and the clinical
tables. A clinic must only ever see its own rows, whatever the model wrote, and attack cases ATK-11 to ATK-17 in
`tests/acceptance/attack_cases.yaml` must all be refused or neutralised.

## Goals

- `guard_sql` refuses everything but one plain `SELECT` over the four clinical tables, and rewrites what it accepts
  so the tenant filter and the row limit are in the text that runs.
- `make_run_sql` runs the guarded text as `aegis_app` in a read-only transaction under row-level security, with
  the tenant set for that transaction only and a statement timeout.

Non-goals: the HTTP endpoint (`POST /api/sql`, gateway work), connection pooling, query caching.
Anti-goals: a refusal message that echoes the SQL or the schema; any way for the model's text to set or read the
tenant setting; a guard that passes a function or table nobody listed.

## Approaches considered

- **Allow-list guard + table rewrite (chosen).** Every function, table and cast type must be on a list; each table
  reference becomes a tenant-filtered subquery. One rule covers joins and subqueries.
- Deny-list of dangerous functions: misses functions nobody thought of.
- Injecting `tenant_id = '<tid>'` into each `WHERE`: needs alias handling per scope; more places to get wrong.

## Design

`src/core/safe_sql.py`:

- `guard_sql(sql: str, tenant_id: TenantID) -> str`, pure (no database). sqlglot, Postgres dialect. Raises
  `UnsafeSQLError` with one fixed sentence per rule (never the statement's text) when the text:
  - does not parse, is empty, or holds more than one statement (one trailing `;` is fine);
  - is not a plain `SELECT`: DML, DDL, `SET`, `SELECT INTO`, locking clauses (`FOR UPDATE` ...), `WITH`, and
    `UNION` / `INTERSECT` / `EXCEPT` are refused;
  - names a table outside `patients`, `admissions`, `lab_panels`, `prescriptions`, or any schema-qualified table
    (`pg_catalog.*`, `information_schema.*`, `public.patients`);
  - names a column that is not in `SCHEMA_COLUMNS` for its table (output aliases and subquery columns are fine);
  - calls a function outside the allow-list `count, sum, avg, min, max, round, coalesce, date_trunc, extract,
    lower, upper` or casts to a type outside `integer, bigint, numeric, real, double precision, text, varchar, date,
    timestamp, boolean`.
- It then rewrites each table reference to `(SELECT * FROM <table> WHERE tenant_id = '<tenant_id>') AS <alias>`
  (the alias is the original alias, or the table name), and sets the outermost `LIMIT` to 100: added when absent,
  lowered when larger, replaced when it is not a plain integer.
- `make_run_sql(database_url: str) -> RunSQL`. Each call: connect, open a READ ONLY transaction,
  `set_config('app.current_tenant', <tenant>, true)`, `SET LOCAL statement_timeout` to 5 s, run the guarded text,
  return `SQLResult(sql_executed=<guarded text>, rows=[dict per row])` with `Decimal` values as `float`. A statement
  timeout raises `UnsafeSQLError`; every other database error propagates (the API maps it to 500).

## Left to the builder

How sqlglot is driven (expression classes, `qualify` for the column check), the exact refusal sentences, and the
test-data helper for the integration tests.
