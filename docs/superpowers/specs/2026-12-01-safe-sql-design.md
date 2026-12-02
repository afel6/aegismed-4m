# Safe SQL runner (`run_sql`) — design

Approved 2026-12-01; size limits and syntax allow-list decided 2026-12-02. Part of M1's core; the project design is
`2026-11-30-aegismed-4m-design.md` (section 7, "Tenant isolation" and "SQL guard").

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

- **Allow-list guard + table rewrite (chosen).** Every function, table, cast type and piece of syntax must be on a
  list; each table reference becomes a tenant-filtered subquery. One rule covers joins and subqueries.
- **Size limits (chosen).** A short text can keep a parser, a planner or name resolution busy for minutes. What is
  larger than a clinician's question is refused before it is parsed. Refusing such shapes one by one never ends.
- Deny-list of dangerous functions: misses functions nobody thought of.
- Injecting `tenant_id = '<tid>'` into each `WHERE`: needs alias handling per scope; more places to get wrong.

## Design

Three files: `src/core/safe_sql.py` (`guard_sql`, the limits and the checks), `src/core/sql_parser.py` (the
allow-lists and the parser held to them) and `src/core/sql_runner.py` (`make_run_sql`).

`guard_sql(sql: str, tenant_id: TenantID) -> str`, pure (no database). sqlglot, Postgres dialect. Raises
`UnsafeSQLError` with one fixed sentence per rule (never the statement's text, which is never logged either) when the
text:

- is larger than a limit. Checked on the text and its tokens before the parser runs: 2000 characters
  (`MAX_SQL_CHARS`), 10 nested `(`, `[`, `{` (`MAX_BRACKET_DEPTH`), 600 tokens (`MAX_TOKENS`), and a number literal of
  more than 30 digits (`MAX_NUMBER_DIGITS`) or in exponent form (`1e400`). Checked on the parsed statement: 6 SELECTs
  (`MAX_SELECTS`) and 2 nested subqueries in FROM (`MAX_DERIVED_DEPTH`). A string literal is bounded by the characters;
- does not parse, is empty, holds more than one statement (one trailing `;` is fine), is nested deeper than sqlglot can
  follow, makes sqlglot fail in any other way, or cannot be sent to Postgres (a NUL or a lone surrogate);
- is not a plain `SELECT`: DML, DDL, `SET`, `SELECT INTO`, locking clauses (`FOR UPDATE` ...), `WITH`, and
  `UNION` / `INTERSECT` / `EXCEPT` are refused, at any depth. A `SELECT` without a table is fine;
- names a table outside `patients`, `admissions`, `lab_panels`, `prescriptions`, or any schema-qualified table
  (`pg_catalog.*`, `information_schema.*`, `public.patients`);
- names a column that is not in `SCHEMA_COLUMNS` for its table or a column of a subquery; or a whole row (`SELECT p
  FROM patients p`). An output alias is fine in GROUP BY, ORDER BY and DISTINCT ON only, as in Postgres;
- uses `alias.name` where Postgres could run it as the function call `name(alias)`. A subquery in FROM may only hold
  columns, stars and aliased expressions, and no aliased star. A name that only a subquery has must be a column of
  every FROM item its qualifier could mean: a subquery never sees itself, and outside FROM the search ends at the
  first SELECT that has the name;
- calls a function outside the allow-list `count, sum, avg, min, max, round, coalesce, date_trunc, extract, lower,
  upper`. The name is plain ASCII and unquoted, or quoted in lower case: `"SUM"` and names with a letter that only
  looks like an ASCII one are other functions to Postgres. `count(DISTINCT a, b)` is refused;
- casts to a type outside `integer, bigint, numeric, real, double precision, text, varchar, date, timestamp, boolean`,
  by the name as written: those ten and Postgres's own spellings of them (`int4`, `character varying`, ...), unquoted.
  An `INTERVAL` literal is a cast to interval;
- uses syntax outside the allow-list (`NODE_ARGS` in `sql_parser.py`: each sqlglot node class a statement may be read
  into, with the only arguments it may carry), or a name longer than 63 bytes, which Postgres would cut. Refused, for
  example: `LATERAL`, `VALUES` and function calls in FROM, `TABLESAMPLE`, `ONLY`, alias column lists, a field of a row
  `(p).x`, arrays and `[`, placeholders, `OPERATOR(...)`, `~`, `^`, bit operators, `COLLATE`, `AT TIME ZONE`,
  `SIMILAR TO`, `OVERLAPS`, `BETWEEN SYMMETRIC`, `ROLLUP` / `CUBE` / `GROUPING SETS`, `E''`, `B''`, `X''` and `N''`
  strings, `UESCAPE`, ORDER BY inside an aggregate and window `EXCLUDE`.

It then rewrites each table reference to `(SELECT * FROM <table> WHERE tenant_id = '<tenant_id>') AS <alias>`
(the alias is the original alias, or the table name), and sets the outermost `LIMIT` to 100: added when absent,
lowered when larger, replaced when it is not a plain integer. `FETCH FIRST n` becomes `LIMIT n` (`WITH TIES` is
dropped). Every identifier is written quoted and comments are left out. The written text is read and checked again: it
must pass every check but the limits, read each table through its tenant filter and carry exactly that `LIMIT`.

`make_run_sql(database_url: str) -> RunSQL`. Each call: connect, open a READ ONLY transaction,
`set_config('app.current_tenant', <tenant>, true)`, `SET LOCAL statement_timeout` to 5 s, run the guarded text,
return `SQLResult(sql_executed=<guarded text>, rows=[dict per row])` with `Decimal` values as `float`. The text goes
out as a prepared statement (the extended protocol), so Postgres itself refuses a second statement in it. A statement
timeout raises `UnsafeSQLError`; every other database error propagates (the API maps it to 500).

The limits bound the guard's own time (a test holds it to one second for slow shapes as large as the limits allow) and
the size of the text Postgres gets, not what Postgres makes of it. It writes out the left side of `BETWEEN` twice and of
`IN` once for each column in its list, and does not look at the statement timeout meanwhile, so nested ones multiply.

## Left to the builder

How sqlglot is driven (expression classes, `qualify` for the column check), the exact refusal sentences, and the
test-data helper for the integration tests.
