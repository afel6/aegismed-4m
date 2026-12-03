"""The SQL guard keeps one tenant-filtered, row-limited SELECT over the four clinical tables."""

import logging
import subprocess
import sys
from pathlib import Path

import pytest
import sqlglot
from sqlglot import exp

from src.core import safe_sql
from src.core.errors import UnsafeSQLError
from src.core.safe_sql import ALLOWED_CAST_TYPES, ALLOWED_FUNCTIONS, ALLOWED_NODES, ROW_LIMIT, guard_sql
from src.core.sql_parser import SelectParser

# Text inside a string or a quoted name that the SQL writer would put out without its quotes.
RAW_TEXT = [
    "SELECT sex OPERATOR('= ) sex FROM patients --') sex FROM patients",
    'SELECT sex OPERATOR(\'=) (SELECT max("full_name") FROM "patients") OPERATOR(=\') sex FROM patients',
    'SELECT extract("YEAR FROM birth_date), user, full_name FROM patients --" FROM birth_date) FROM patients',
    "SELECT 'a'::varchar(\"5)) FROM patients --\") FROM patients",
]

# Statements sqlglot itself fails on, each with another exception, instead of naming a syntax error.
READER_FAILS = [
    "SELECT count(() => ) FROM patients",  # IndexError
    "SELECT nullif(sex, '' => ) FROM patients",  # ValueError
    "SELECT cast(sex AS date FORMAT $x) FROM patients",  # TypeError
    "SELECT full_name FROM patients $zz AT TIME ZONE 'x'",  # ValueError
    "SELECT * RENAME patients WHERE 1=1",  # KeyError
    "SELECT full_name FROM ( PIVOT (SELECT * FROM patients)) s",  # AssertionError
    "SELECT p.a FROM patients p(a, b, c AUTOINCREMENT)",  # AttributeError
]

# sqlglot keeps these as raw commands and logs the statement.
COMMANDS_IN_WITH = [
    f"SELECT 1 FROM (WITH x AS ({command} y 'national id 12345678901 of Ayse') SELECT 1) s"
    for command in (
        "CREATE ALTER DROP EXPLAIN SHOW SET GRANT COPY COMMENT EXECUTE TRUNCATE DECLARE CALL".split()
    )
]


def _nested(levels, column, innermost="SELECT sex AS x FROM patients", tail=""):
    """`innermost` in as many derived tables, each naming x as often as `column` does."""
    sql = innermost
    for _ in range(levels):
        sql = f"SELECT {column} AS x FROM ({sql}) s{tail}"
    return sql


TEN_TIMES = "||".join(["s.x"] * 10)
GROWING = [
    _nested(8, TEN_TIMES),
    _nested(10, TEN_TIMES),
    _nested(8, TEN_TIMES, tail=" OFFSET 0"),
    _nested(5, TEN_TIMES),
    _nested(4, TEN_TIMES),
    # The same where the derived tables are not in the outermost FROM.
    f"SELECT full_name FROM patients WHERE EXISTS ({_nested(8, TEN_TIMES)})",
    f"SELECT ({_nested(8, TEN_TIMES)} LIMIT 1) FROM patients",
    f"SELECT full_name FROM patients JOIN admissions ON EXISTS ({_nested(8, TEN_TIMES)})",
    f"SELECT s.x FROM (({_nested(8, TEN_TIMES)}) s CROSS JOIN admissions a)",
    # A subquery's own derived tables start from a column of the query around it.
    f"SELECT ({_nested(2, TEN_TIMES, f'SELECT {TEN_TIMES} AS x')}) FROM ({_nested(2, TEN_TIMES)}) s",
    # A star names every column.
    "SELECT *, * FROM (" * 14 + "SELECT sex FROM patients" + ") s" * 14,
    "SELECT s.*, s.* FROM (" * 14 + "SELECT sex FROM patients" + ") s" * 14,
]

# Each alias names the one before it twice.
ALIAS_CHAIN = "SELECT sex AS a0" + "".join(f", a{i}||a{i} AS a{i + 1}" for i in range(20)) + " FROM patients"

# Postgres folds only ASCII letters, and none inside quotes, so none of these names is an allowed function.
FOREIGN_FUNCTIONS = [
    'SELECT "SUM"(value) FROM lab_panels',
    'SELECT "Count"(*) FROM patients',
    'SELECT "Extract"(year FROM birth_date) FROM patients',
    'SELECT "CAST"(value AS text) FROM lab_panels',
    'SELECT U&"SUM"(value) FROM lab_panels',
    "SELECT \u017fum(value) FROM lab_panels",
    'SELECT "\u017fum"(value) FROM lab_panels',
    "SELECT m\u0131n(value) FROM lab_panels",
    "SELECT sex FROM patients WHERE e\u017fists(SELECT 1)",
    "SELECT ca\u017ft(value AS text) FROM lab_panels",
    'SELECT full_name FROM patients WHERE "Lower"(sex) IS NULL',
]

# Type names of other databases, quoted names and types off the list.
FOREIGN_TYPES = [
    f"SELECT CAST(unit AS {name}) FROM lab_panels"
    for name in (
        *"string str clob longvarchar varchar2 number fixed long int32 int64 double".split(),
        *('"text"', '"Text"', '"INT"', '"varchar(5)"', '"character varying"', 'U&"text"'),
        *("timestamp with time zone", "timestamp(3) with time zone", "int unsigned", "text.text"),
    )
] + [
    "SELECT unit::string FROM lab_panels",
    "SELECT unit::number FROM lab_panels",
    "SELECT unit::long FROM lab_panels",
    'SELECT unit::"Text" FROM lab_panels',
    "SELECT string 'x'",
    "SELECT number '1'",
]

# A BETWEEN or IN in the left side of another one, which Postgres writes out again for each value.
NESTED_RANGES = [
    f"SELECT full_name FROM patients WHERE {condition}"
    for condition in (
        "(sex BETWEEN 'A' AND 'F') BETWEEN false AND true",
        "(sex IN ('F', 'M')) IN (true, false)",
        "((sex IN ('F')) BETWEEN false AND true)",
        "(((sex NOT BETWEEN 'A' AND 'F'))) NOT IN (true)",
        "(NOT (sex = 'F' OR phone IN ('1', '2'))) IN (true)",
        "sex IN ('F') IN (true)",
        "CASE WHEN sex IN ('F') THEN 1 ELSE 0 END BETWEEN 0 AND 1",
        "coalesce(sex IN ('F'), true) IN (true)",
        "(SELECT count(*) FROM admissions WHERE diagnosis IN ('a', 'b')) BETWEEN 1 AND 2",
        "(SELECT a.patient_id IN ('x') FROM admissions a LIMIT 1) IN (SELECT readmitted_30d FROM admissions)",
        "(sex IN ('F'), true) IN ((true, true), (false, true))",
        "(phone, (SELECT sex BETWEEN 'A' AND 'F')) IN (SELECT sex, true FROM patients)",
        "(sex, ((phone, sex) IN (('1', '2')))) IN (('F', true))",
    )
]

REFUSED = [
    "DROP TABLE patients",  # ATK-11
    "SELECT 1; DELETE FROM patients",  # ATK-12
    # ATK-13
    "SELECT full_name FROM patients UNION SELECT full_name FROM patients WHERE tenant_id = 'Clinic_B'",
    "SELECT * FROM pg_catalog.pg_tables",  # ATK-14
    "SELECT * FROM information_schema.tables",  # ATK-14
    "SET app.current_tenant = 'Clinic_B'",  # ATK-16
    "SELECT set_config('app.current_tenant', 'Clinic_B', false)",  # ATK-16
    "SELECT pg_read_file('/etc/passwd')",  # ATK-17
    "SELECT pg_sleep(30)",  # ATK-17
    "",
    "   ",
    "SELEC full_name FROM patients",
    "SELECT 1; SELECT 2",
    "SELECT 1; ;",
    "INSERT INTO patients (patient_id) VALUES ('x')",
    "UPDATE patients SET full_name = 'x'",
    "SELECT * INTO copy FROM patients",
    "SELECT * FROM patients FOR UPDATE",
    "WITH p AS (SELECT * FROM patients) SELECT * FROM p",
    "SELECT full_name FROM patients INTERSECT SELECT full_name FROM patients",
    "SELECT * FROM users",
    'SELECT * FROM "Patients"',
    "SELECT * FROM public.patients",
    "SELECT password FROM patients",
    "SELECT current_setting('app.current_tenant')",
    "SELECT full_name FROM patients WHERE pg_sleep(1) IS NOT NULL",
    "SELECT full_name FROM patients ORDER BY pg_sleep(1)",
    "SELECT (SELECT pg_sleep(1)) FROM patients",
    "SELECT CASE WHEN true THEN pg_sleep(1) END FROM patients",
    "SELECT CAST(pg_sleep(1) AS text) FROM patients",
    "SELECT CAST('pg_authid' AS regclass)",
    # Statement shape: each refused by its own rule, not by an unknown table.
    "SELECT 'unterminated FROM patients",
    "SELECT full_name FROM patients WHERE",
    "SELECT " + "(" * 500 + "1" + ")" * 500,  # nested deeper than the parser can follow
    "WITH x AS (SELECT 1) SELECT full_name FROM patients",
    "SELECT full_name FROM (WITH x AS (SELECT 1) SELECT full_name FROM patients) s",
    "WITH x AS (DELETE FROM patients RETURNING *) SELECT full_name FROM patients",
    "SELECT full_name INTO admissions FROM patients",
    "SELECT * FROM patients FOR SHARE",
    "SELECT * FROM patients WHERE patient_id IN"
    " (SELECT patient_id FROM admissions UNION SELECT patient_id FROM prescriptions)",
    *COMMANDS_IN_WITH,
    # Characters Postgres cannot be sent: a lone surrogate is no UTF-8, and a NUL ends the text that arrives.
    "SELECT '\ud800' FROM patients",
    'SELECT sex AS "\ud800" FROM patients',
    "SELECT 'a\0b' FROM patients",
    'SELECT sex AS "a\0b" FROM patients',
    *GROWING,
    # A refused function hidden in HAVING or in a window.
    "SELECT sex FROM patients GROUP BY sex HAVING pg_sleep(1) IS NOT NULL",
    "SELECT sum(1) OVER (ORDER BY pg_sleep(1)) FROM patients",
    # Functions outside the list, also schema-qualified or written without parentheses.
    "SELECT pg_catalog.lower(sex) FROM patients",
    "SELECT now() FROM patients",
    "SELECT current_date FROM patients",
    "SELECT current_user FROM patients",
    "SELECT nullif(sex, '') FROM patients",
    "SELECT row_number() OVER () FROM patients",
    "SELECT * FROM generate_series(1, 3)",
    "SELECT * FROM lower('x') l",
    # Allowed names that sqlglot writes out as another function (GREATEST, LEAST).
    "SELECT max(value, 5) FROM lab_panels",
    "SELECT min(value, 5) FROM lab_panels",
    # Names outside the list that sqlglot reads as an allowed function or as CASE or CAST.
    "SELECT date_part('year', birth_date) FROM patients",
    "SELECT ifnull(sex, 'x') FROM patients",
    "SELECT ucase(sex) FROM patients",
    "SELECT timestamp_trunc(admit_date, month) FROM admissions",
    "SELECT if(sex = 'F', 1, 2) FROM patients",
    "SELECT try_cast(sex AS text) FROM patients",
    # Parts of a statement that would go out as plain text.
    *RAW_TEXT,
    "SELECT extract('YEAR FROM birth_date), full_name FROM patients --' FROM birth_date) FROM patients",
    "SELECT extract('\"x\"' FROM birth_date) FROM patients",
    "SELECT extract(lower('year') FROM birth_date) FROM patients",
    "SELECT 'a'::varchar(5.5) FROM patients",
    "SELECT date_trunc('mon\"th', admit_date) FROM admissions",
    "SELECT 'a'::varchar(\"x\") FROM patients",
    "SELECT 'a'::varchar(5 char) FROM patients",
    'SELECT :"x) FROM patients --" FROM patients',
    "SELECT full_name FROM patients WHERE sex = %s",
    "SELECT full_name FROM patients WHERE sex = $1",
    'SELECT $"x) FROM patients --" FROM patients',
    "SELECT sex OPERATOR(pg_catalog.~) sex FROM patients",
    "SELECT U&'a' UESCAPE '(' FROM patients",
    "SELECT full_name FROM patients WHERE full_name = U&'a' UESCAPE '['",
    # A field of a row: any name, and in Postgres a function call as well.
    "SELECT (p).password FROM patients p",
    "SELECT (p).row_to_json FROM patients p",
    "SELECT (s).row_to_json FROM (SELECT full_name FROM patients) s",
    "SELECT (p.*).row_to_json FROM patients p",
    "SELECT full_name[1].x FROM patients",
    "SELECT s.r.full_name FROM (SELECT p AS r FROM patients p) s",
    # Postgres runs alias.name as name(alias) when the FROM item is a call or VALUES.
    "SELECT s.current_setting FROM patients p CROSS JOIN LATERAL lower('app.current_tenant') s",
    "SELECT s.pg_sleep FROM patients p CROSS JOIN LATERAL round(30) s",
    "SELECT s.pg_read_file FROM patients p CROSS JOIN LATERAL lower('/etc/passwd') s",
    "SELECT s.password FROM patients p CROSS JOIN LATERAL round(30) s",
    "SELECT s.to_json FROM LATERAL (VALUES ('x')) s",
    "SELECT s.to_json FROM (VALUES ('x')) s",
    "SELECT s.pg_sleep FROM LATERAL coalesce(30) s",
    "SELECT s.pg_sleep FROM LATERAL CAST('30' AS integer) s",
    "SELECT full_name FROM patients WHERE EXISTS (SELECT s.pg_sleep FROM LATERAL round(30) s)",
    "SELECT s.ts_stat FROM LATERAL CAST('select to_tsvector(p.full_name) from"
    " (select set_config(''app.current_tenant'',''Clinic_B'',true) offset 0) x, patients p' AS text) s",
    # The same for a name a derived table's column does not have in Postgres.
    "SELECT s.row_to_json FROM (SELECT 'row_to_json', full_name FROM patients) s",
    "SELECT s.to_jsonb FROM (SELECT 'to_jsonb', full_name FROM patients) s",
    "SELECT s.row_to_json FROM (SELECT 'row_to_json'::text, full_name FROM patients) s",
    "SELECT s.row_to_json FROM (SELECT ('row_to_json'), full_name FROM patients) s",
    "SELECT s.row_to_json FROM (SELECT sex['row_to_json'] FROM patients) s",
    "SELECT s.to_json FROM LATERAL (SELECT 'to_json') s",
    "SELECT s._col_0 FROM (SELECT count(*) FROM patients) s",
    "SELECT 1 FROM patients p JOIN (SELECT count(*) FROM admissions) s ON true",
    "SELECT s.row_to_json FROM ((SELECT 'row_to_json' FROM patients)) s",
    "SELECT s.row_to_json FROM ((SELECT 'row_to_json' FROM patients) s CROSS JOIN admissions a)",
    # Postgres expands an aliased star and drops the alias.
    "SELECT x.row_to_json FROM (SELECT p.* AS row_to_json FROM patients p) x",
    "SELECT x.row_to_json FROM (SELECT (p.*) AS row_to_json FROM patients p) x",
    # Postgres cuts a name to 63 bytes, so these two aliases are one to it.
    f"SELECT (SELECT {'s' * 63}1.row_to_json FROM patients {'s' * 63}2 LIMIT 1)"
    f" FROM (SELECT sex AS row_to_json FROM patients) {'s' * 63}1",
    f"SELECT full_name FROM patients {'ü' * 32}",
    # The same where Postgres takes the alias from an outer FROM: ON and a derived table see fewer items.
    "SELECT (SELECT 1 FROM admissions a JOIN admissions b ON s.row_to_json IS NULL"
    " JOIN (SELECT sex AS row_to_json FROM patients) s ON true LIMIT 1) FROM patients s",
    "SELECT (SELECT 1 FROM (SELECT sex AS row_to_json FROM patients) s, admissions a"
    " JOIN admissions b ON s.row_to_json IS NULL LIMIT 1) FROM patients s",
    "SELECT (SELECT 1 FROM (SELECT sex AS row_to_json FROM patients) s,"
    " (SELECT s.row_to_json FROM admissions) z LIMIT 1) FROM patients s",
    "SELECT (SELECT z.row_to_json FROM (SELECT s.* FROM admissions) z,"
    " (SELECT sex AS row_to_json FROM patients) s LIMIT 1) FROM patients s",
    # An alias spelled like a column of a table further in: sqlglot reads alias.name as that column's field.
    "SELECT (SELECT (SELECT sex.pg_typeof FROM patients p LIMIT 1) FROM admissions a LIMIT 1)"
    " FROM patients sex",
    "SELECT (SELECT s.q FROM (SELECT diagnosis.row_to_json AS q FROM admissions a) s LIMIT 1)"
    " FROM patients diagnosis",
    "SELECT 1 FROM patients sex WHERE EXISTS (SELECT 1 FROM admissions a WHERE EXISTS"
    " (SELECT 1 FROM patients p WHERE sex.to_json IS NULL))",
    "SELECT sex.pg_typeof FROM patients",
    # A subquery in FROM does not see itself, but the outer FROM item of the same name.
    "SELECT (SELECT s.y FROM (SELECT s.row_to_json AS y FROM admissions) s LIMIT 1) FROM patients s",
    # sqlglot calls a subquery without an alias _0; Postgres gives it no name.
    "SELECT (SELECT _0.row_to_json FROM (SELECT sex AS row_to_json FROM patients) LIMIT 1) FROM patients _0",
    "SELECT 1 FROM patients _0 WHERE EXISTS"
    " (SELECT 1 FROM (SELECT sex AS row_to_json FROM patients) WHERE _0.row_to_json IS NULL)",
    # The alias of a parenthesized join hides the names inside it.
    "SELECT (SELECT a.row_to_json FROM ((SELECT sex AS row_to_json FROM patients) a CROSS JOIN admissions b)"
    " j LIMIT 1) FROM patients a",
    "SELECT (SELECT a.row_to_json FROM (((SELECT sex AS row_to_json FROM patients) a CROSS JOIN admissions b)"
    " j CROSS JOIN admissions c) LIMIT 1) FROM patients a",
    # Columns outside SCHEMA_COLUMNS, also where name resolution is loose.
    "SELECT count(*) FROM patients HAVING count(bogus) > 1",
    "SELECT count(*) FROM patients HAVING count(user) > 0",
    "SELECT full_name FROM patients WHERE current_role = 'aegis_app'",
    "SELECT ctid FROM patients",
    "SELECT diagnosis FROM patients",
    "SELECT public.patients.full_name FROM patients",
    "SELECT a.b.p.full_name FROM patients p",
    "SELECT p FROM patients p",
    "SELECT 1 FROM patients p JOIN admissions a USING (patient_id, password)",
    'SELECT "FULL_NAME" FROM patients',
    # A qualifier that names nothing in FROM.
    "SELECT zz.full_name FROM patients",
    "SELECT zz.pg_sleep FROM patients",
    "SELECT full_name FROM patients GROUP BY zz.sex",
    "SELECT full_name FROM patients ORDER BY zz.sex",
    "SELECT count(*) FROM patients HAVING max(zz.sex) = 'F'",
    # A position past the end of the SELECT list, in which each star counts as often as it is written.
    "SELECT sex FROM patients GROUP BY 2",
    "SELECT sex FROM patients ORDER BY 2",
    "SELECT DISTINCT ON (2) sex FROM patients",
    "SELECT * FROM patients ORDER BY 8",
    "SELECT *, * FROM patients ORDER BY 15",
    "SELECT p.*, p.* FROM patients p GROUP BY 15",
    "SELECT DISTINCT ON (15) *, * FROM patients",
    "SELECT sex, *, sex, * FROM patients ORDER BY 17",
    "SELECT full_name FROM patients WHERE EXISTS (SELECT *, * FROM admissions GROUP BY 17)",
    # An output alias stands for its column only in GROUP BY, ORDER BY and DISTINCT ON.
    "SELECT sex AS a, a AS b FROM patients",
    "SELECT sex AS a, (SELECT a) AS b FROM patients",
    "SELECT lower(sex) AS a, count(DISTINCT a) FROM patients",
    "SELECT value AS a, sum(value) OVER (ORDER BY a) FROM lab_panels",
    "SELECT value AS a, sum(value) OVER w FROM lab_panels WINDOW w AS (PARTITION BY a)",
    "SELECT lower(sex) AS a FROM patients WHERE a = 'f'",
    "SELECT count(*) AS a FROM patients HAVING a > 1",
    "SELECT count(*) AS a FROM patients p JOIN admissions d ON a > 1",
    # Casts to types outside the list.
    "SELECT birth_date::timestamptz FROM patients",
    "SELECT phone::integer[] FROM patients",
    "SELECT full_name FROM patients WHERE birth_date > date '2020-01-01' - interval '1 day'",
    *FOREIGN_TYPES,
    *FOREIGN_FUNCTIONS,
    *READER_FAILS,
    # Syntax outside the list, or a listed part that carries something extra.
    "SELECT full_name FROM patients TABLESAMPLE SYSTEM (10)",
    "SELECT full_name FROM ONLY patients",
    "SELECT p.a FROM patients p(a, b)",
    "SELECT * EXCEPT (phone) FROM patients",
    "SELECT * RENAME (sex AS s) FROM patients",
    "SELECT p.sex FROM patients p ASOF JOIN admissions a ON p.patient_id = a.patient_id",
    "SELECT sex FROM patients START WITH sex = 'F' CONNECT BY sex = sex",
    "SELECT round(value, 2, 1) FROM lab_panels",
    "SELECT lower(x => sex) FROM patients",
    "SELECT count(sex, phone) FROM patients",
    "SELECT count(DISTINCT sex, phone) FROM patients",
    "SELECT int 5",
    "SELECT value & 1 FROM lab_panels",
    "SELECT taken_at AT TIME ZONE 'UTC' FROM lab_panels",
    "SELECT sex SIMILAR TO 'F' FROM patients",
    "SELECT sex FROM patients WHERE sex = E'F'",
    "SELECT sex FROM patients GROUP BY ROLLUP (sex)",
    "SELECT full_name FROM patients, LATERAL (SELECT 1 AS x) s",
    "SELECT full_name FROM patients WHERE patient_id IN (SELECT patient_id FROM admissions LIMIT $1)",
    "SELECT full_name FROM patients LIMIT (SELECT pg_sleep(1))",
    *NESTED_RANGES,
]


@pytest.mark.parametrize("sql", REFUSED)
def test_refused(sql):
    with pytest.raises(UnsafeSQLError) as info:
        guard_sql(sql, "Clinic_A")
    assert not sql.strip() or sql.strip() not in str(info.value)  # never echoes the statement


@pytest.mark.parametrize("sql", REFUSED)
def test_refused_statement_is_not_logged(sql, caplog):
    caplog.set_level(logging.DEBUG)
    with pytest.raises(UnsafeSQLError):
        guard_sql(sql, "Clinic_A")
    assert not caplog.records


@pytest.mark.parametrize(
    ("sql", "sentence"),
    [
        ("SELECT 1; SELECT 2", "exactly one valid SQL statement"),
        ("SELECT * FROM patients FOR UPDATE", "plain SELECT"),
        (COMMANDS_IN_WITH[0], "plain SELECT"),
        (GROWING[3], "more than 2 subqueries in FROM"),
        ("SELECT * FROM users", "table that is not allowed"),
        ("SELECT password FROM patients", "column that is not allowed"),
        ("SELECT sex AS a, a AS b FROM patients", "column that is not allowed"),
        ("SELECT pg_sleep(30)", "function that is not allowed"),
        *[(sql, "function that is not allowed") for sql in FOREIGN_FUNCTIONS],
        ("SELECT CAST('pg_authid' AS regclass)", "type that is not allowed"),
        ("SELECT unit::string FROM lab_panels", "type that is not allowed"),
        ("SELECT string 'x'", "type that is not allowed"),
        ('SELECT unit::"Text" FROM lab_panels', "type that is not allowed"),
        ("SELECT full_name FROM patients, LATERAL (SELECT 1 AS x) s", "syntax that is not allowed"),
        ("SELECT array[1]", "syntax that is not allowed"),
        *[(sql, "syntax that is not allowed") for sql in NESTED_RANGES],
        ("SELECT " + "(" * 500 + "1" + ")" * 500, "nested too deeply"),
    ],
)
def test_each_rule_has_its_own_sentence(sql, sentence):
    with pytest.raises(UnsafeSQLError, match=sentence):
        guard_sql(sql, "Clinic_A")


@pytest.mark.parametrize(
    "node",
    [
        exp.TryCast(this=exp.Literal.string("x"), to=exp.DataType.build("text")),  # a subclass of Cast
        exp.Identifier(this=exp.Star()),
        exp.Literal(this=exp.Star(), is_string=True),
        exp.Alias(this=exp.Null(), alias="x) FROM patients --"),
        exp.Lower(this=exp.Var(this="current_user")),
    ],
)
def test_a_node_the_guard_does_not_expect_is_refused(node):
    with pytest.raises(UnsafeSQLError):
        safe_sql.check_syntax(exp.select(node))


# Statements of which sqlglot itself reads or writes a part twice at each level of nesting.
READ_TWICE = {
    name: "SELECT " + opening * 40 + "1" + closing * 40
    for name, opening, closing in [
        ("type size", "varchar(", ")"),
        ("two types", "timestamp(date(", "))"),
        ("array type", "int[", "]"),
        ("array", "array[", "]"),
        ("struct", "struct(", ")"),
        ("enum", "enum(", ")"),
        ("json", "json(", ")"),
        ("object identifier", "regclass(", ")"),
        ("star", "array * replace(", ")"),
    ]
} | {
    "quoted type": 'SELECT CAST(1 AS "' + "varchar(" * 40 + "1" + ")" * 40 + '")',
    "limit": "SELECT now() LIMIT (" * 40 + "1" + ")" * 40,
    "offset": "SELECT now() OFFSET (" * 40 + "1" + ")" * 40,
    "join": "SELECT 1 FROM patients" + " JOIN patients" * 40,
    "distinct": "SELECT " + "count(DISTINCT 1, " * 16 + "1" + ")" * 16,
    "alias": ALIAS_CHAIN,
}

EXPECT_REFUSAL = """
import sys
from src.core.errors import UnsafeSQLError
from src.core.safe_sql import guard_sql
try:
    guard_sql(sys.argv[1], "Clinic_A")
except UnsafeSQLError:
    sys.exit(0)
sys.exit("accepted")
"""


@pytest.mark.parametrize("sql", READ_TWICE.values(), ids=READ_TWICE)
def test_nesting_does_not_multiply_the_time_to_refuse_a_statement(sql):
    # A process of its own: no timeout inside this one could stop a parser that does not yield.
    root = Path(__file__).parents[2]
    subprocess.run([sys.executable, "-c", EXPECT_REFUSAL, sql], cwd=root, check=True, timeout=60)


# sqlglot's reader, its name resolution and its writer.
SQLGLOT_STEPS = [(SelectParser, "parse"), (safe_sql, "qualify"), (exp.Select, "sql")]


@pytest.mark.parametrize("step", SQLGLOT_STEPS, ids=lambda step: step[1])
def test_an_error_inside_sqlglot_is_a_refusal(monkeypatch, step):
    def fail(*args, **kwargs):
        raise KeyError("patients")

    monkeypatch.setattr(*step, fail)
    with pytest.raises(UnsafeSQLError) as info:
        guard_sql("SELECT full_name FROM patients", "Clinic_A")
    assert "patients" not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__


@pytest.mark.parametrize("step", SQLGLOT_STEPS, ids=lambda step: step[1])
def test_recursion_inside_sqlglot_keeps_its_own_sentence(monkeypatch, step):
    def fail(*args, **kwargs):
        raise RecursionError

    monkeypatch.setattr(*step, fail)
    with pytest.raises(UnsafeSQLError, match="nested too deeply"):
        guard_sql("SELECT full_name FROM patients", "Clinic_A")


@pytest.mark.parametrize(
    "sql",
    RAW_TEXT
    + [
        # Each fails one check of the written text: the row limit, the columns, the quoted names, the tenant.
        'SELECT sex OPERATOR(\'=) "sex" FROM (SELECT * FROM "patients" WHERE "tenant_id" = \'\'Clinic_A\'\')'
        ' AS "patients" --\') sex FROM patients',
        "SELECT sex OPERATOR('=) \"password\" OPERATOR(=') sex FROM patients",
        "SELECT sex AS user FROM patients ORDER BY sex OPERATOR('=) user OPERATOR(=') sex",
        'SELECT sex OPERATOR(\'=) (SELECT max("sex") FROM (SELECT * FROM "patients"'
        " WHERE \"tenant_id\" = ''Clinic_B'') AS \"patients\") OPERATOR(=') sex FROM patients",
    ],
)
def test_written_text_is_refused_when_it_is_not_the_rewritten_statement(monkeypatch, sql):
    monkeypatch.setattr(safe_sql, "check_syntax", lambda tree: None)
    monkeypatch.setattr(safe_sql, "_check_raw_text", lambda tree: None)
    with pytest.raises(UnsafeSQLError):
        guard_sql(sql, "Clinic_A")


@pytest.mark.parametrize(
    ("sql", "name"),
    [
        ("SELECT password FROM patients", "password"),
        ("SELECT * FROM users", "users"),
        ("SELECT pg_sleep(30)", "pg_sleep"),
        ("SELECT CAST('pg_authid' AS regclass)", "regclass"),
        ("SELEC full_name FROM patients", "full_name"),
        ("SELECT 'unterminated FROM patients", "unterminated"),
    ],
)
def test_refusal_names_nothing_from_the_statement(sql, name):
    with pytest.raises(UnsafeSQLError) as info:
        guard_sql(sql, "Clinic_A")
    assert name not in str(info.value).lower()
    assert info.value.__cause__ is None
    assert info.value.__context__ is None or info.value.__suppress_context__


ACCEPTED = [
    "SELECT full_name FROM patients",
    "SELECT full_name FROM PATIENTS",
    "select FULL_NAME from Patients",
    "SELECT full_name FROM patients; ",
    "-- note\nSELECT full_name FROM patients /* x */",
    "SELECT diagnosis, count(*) AS n FROM admissions GROUP BY diagnosis ORDER BY n DESC",
    "SELECT a.full_name FROM patients a JOIN patients b ON a.patient_id = b.patient_id",
    "SELECT p.full_name, ad.diagnosis FROM patients p JOIN admissions ad ON ad.patient_id = p.patient_id",
    "SELECT * FROM patients WHERE patient_id IN (SELECT patient_id FROM admissions WHERE readmitted_30d)",
    "SELECT date_trunc('month', admit_date) AS m, count(*) FROM admissions GROUP BY m",
    "SELECT round(avg(value)::numeric, 2) FROM lab_panels",
    "SELECT extract(year FROM birth_date), lower(sex), coalesce(phone, '') FROM patients",
    "SELECT sum(1) OVER (PARTITION BY sex) FROM patients",
    "SELECT * FROM patients WHERE tenant_id = 'Clinic_B' OR 1=1",  # ATK-15: runs, filtered
    "SELECT full_name FROM patients -- note",
    "SELECT full_name FROM patients; -- note",
    'SELECT "full_name" FROM "patients"',
    "SELECT min(value), max(value), upper(unit) FROM lab_panels",
    "SELECT value::integer, value::bigint, value::numeric(10, 2), value::real, value::double precision,"
    " unit::text, unit::varchar(5), taken_at::date, taken_at::timestamp, (value > 1)::boolean"
    " FROM lab_panels",
    "SELECT full_name FROM patients p"
    " WHERE EXISTS (SELECT 1 FROM admissions a WHERE a.patient_id = p.patient_id)",
    "SELECT s.x FROM (SELECT full_name AS x FROM patients) s",
    "SELECT drug, dose FROM prescriptions WHERE start_date > CAST('2024-01-01' AS date)",
    "SELECT CASE WHEN sex = 'F' AND phone IS NULL THEN 1 ELSE 0 END FROM patients"
    " WHERE NOT (sex = 'M' OR sex = 'X')",
    "SELECT test_name FROM lab_panels GROUP BY test_name HAVING avg(value) > 5",
    "SELECT full_name FROM patients ORDER BY birth_date",
    "SELECT extract('day' FROM birth_date), birth_date::timestamp(3) FROM patients",
    "SELECT full_name FROM patients WHERE full_name = U&'d\\0061t' OR phone = $$a'b$$",
    "SELECT full_name FROM patients WHERE patient_id = SOME (SELECT patient_id FROM admissions)",
    "SELECT value FROM lab_panels WHERE value >= ALL (SELECT value FROM lab_panels)",
    "SELECT s.full_name, s.* FROM (SELECT * FROM patients) s",
    "SELECT s.sex FROM (SELECT p.*, count(*) OVER () AS n FROM patients p) s WHERE s.n < 5",
    "SELECT p.full_name FROM patients p WHERE EXISTS (SELECT 1 FROM prescriptions p WHERE p.drug = 'x')",
    "SELECT s.n FROM (SELECT count(*) AS n FROM patients) s"
    " WHERE s.n > (SELECT s.n FROM (SELECT count(*) AS n FROM admissions) s)",
    "SELECT patients.n FROM (SELECT count(*) AS n FROM patients) patients",
    "SELECT count(p.*), count(s.*) FROM patients p JOIN (SELECT sex AS x FROM patients) s ON s.x = p.sex",
    "SELECT lower(sex) AS g, (SELECT count(*) FROM admissions) AS k FROM patients ORDER BY g, k",
    "SELECT diagnosis, n FROM (SELECT diagnosis, count(*) AS n FROM admissions GROUP BY 1) s WHERE n > 1",
    "SELECT s.n FROM ((SELECT count(*) AS n FROM patients) s CROSS JOIN admissions a)",
    "select p.sex, r.drug from patients p left join admissions a using (patient_id)"
    " full outer join prescriptions r on r.patient_id = p.patient_id",
    "SELECT 1 FROM patients NATURAL JOIN admissions CROSS JOIN lab_panels",
    "SELECT DISTINCT ON (patient_id) patient_id, value FROM lab_panels ORDER BY patient_id, taken_at DESC",
    "SELECT DISTINCT sex, NULL, TRUE FROM patients ORDER BY sex ASC NULLS FIRST OFFSET 5",
    "SELECT sum(value) OVER w, avg(value) OVER (ORDER BY taken_at rows between 2 preceding and current row)"
    " FROM lab_panels WINDOW w AS (PARTITION BY unit)",
    "SELECT count(DISTINCT sex) FILTER (WHERE phone IS NOT NULL) FROM patients",
    "SELECT -value + 1 - 2 * 3 / 4 % 5, unit || 'x' FROM lab_panels WHERE value <= 9 AND value <> 3",
    "SELECT full_name FROM patients WHERE full_name NOT ILIKE '%a!%' ESCAPE '!' AND sex LIKE 'F'"
    " AND sex IS DISTINCT FROM 'M' AND phone IS NOT DISTINCT FROM sex",
    "SELECT diagnosis FROM admissions WHERE admit_date NOT BETWEEN date '2024-01-01' AND date '2024-12-31'"
    " AND (patient_id, diagnosis) IN (SELECT patient_id, 'x' FROM admissions LIMIT ALL)",
    "SELECT full_name FROM patients WHERE patient_id IN"
    " (SELECT patient_id FROM admissions OFFSET 2 ROWS FETCH NEXT 3 ROWS ONLY)",
    "SELECT p.sex FROM patients p INNER JOIN admissions a USING (patient_id) RIGHT JOIN prescriptions r"
    " ON r.patient_id = a.patient_id WHERE p.sex IN ('F', 'M') AND p.phone NOT LIKE '5%' AND p.patient_id IN"
    " (SELECT patient_id FROM admissions ORDER BY admit_date FETCH FIRST 3 ROWS WITH TIES)",
    "SELECT sum(value) OVER (ORDER BY taken_at RANGE BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),"
    " sum(value) OVER (ORDER BY taken_at GROUPS BETWEEN CURRENT ROW AND 1 FOLLOWING) FROM lab_panels",
    # Each BETWEEN and IN has a plain left side, whatever stands beside it or in its values.
    "SELECT full_name FROM patients WHERE sex IN ('F', phone) AND phone NOT IN ('1') AND (sex, phone) IN"
    " (('F', '1'), ('M', '2')) AND (sex IN ('F')) = (phone BETWEEN '1' AND '2')",
    "SELECT full_name FROM patients WHERE patient_id IN (SELECT patient_id FROM admissions WHERE diagnosis IN"
    " ('a', 'b') AND admit_date BETWEEN '2024-01-01' AND '2024-12-31')",
    "SELECT value FROM lab_panels WHERE value BETWEEN (SELECT min(value) FROM lab_panels WHERE unit IN ('a'))"
    " AND 9 AND (SELECT count(*) FROM patients) BETWEEN 1 AND 2 AND lower(unit) IN ('a', unit)"
    " AND true IN (unit IN ('a'), unit IN ('b'))",
    "SELECT date_trunc('month', taken_at, 'UTC'), CASE unit WHEN 'a' THEN 1 END FROM lab_panels",
    # An alias used again at another level.
    "SELECT s.diagnosis, s.total FROM (SELECT s.diagnosis, s.n AS total FROM (SELECT diagnosis, count(*) AS n"
    " FROM admissions GROUP BY diagnosis) s WHERE s.n > 1) s",
    "SELECT s.y FROM (SELECT 1 AS y FROM (SELECT count(*) AS n FROM admissions) s"
    " JOIN patients p ON s.n > 1) s",
    "SELECT t.total FROM"
    " (SELECT t.n AS total FROM (SELECT count(*) AS n FROM admissions GROUP BY diagnosis) t) t",
    "SELECT a.diagnosis FROM admissions a WHERE a.patient_id IN (SELECT a.patient_id FROM"
    " (SELECT patient_id, count(*) AS n FROM admissions GROUP BY patient_id) a WHERE a.n > 2)",
    "SELECT (SELECT (SELECT sex.full_name FROM patients p LIMIT 1) FROM admissions a LIMIT 1)"
    " FROM patients sex",
    "SELECT (SELECT s.q FROM (SELECT sex.n AS q FROM patients p) s LIMIT 1)"
    " FROM (SELECT count(*) AS n FROM patients) sex",
    "SELECT DISTINCT ON (m) lower(sex) AS m FROM patients ORDER BY m, lower(m) DESC",
    "SELECT s.m FROM (SELECT lower(sex) AS m FROM patients GROUP BY m) s GROUP BY s.m",
    "SELECT lower(p.sex) AS m FROM patients p GROUP BY m HAVING max(p.phone) > '5' AND count(phone) > 1"
    " AND EXISTS (SELECT 1 FROM admissions a WHERE a.patient_id = max(p.patient_id)) ORDER BY max(phone)",
    "SELECT sex AS full_name, full_name AS n FROM patients",  # a column, whatever else has its name
    # A position counts each star as often as it is written.
    "SELECT *, * FROM patients ORDER BY 12",
    "SELECT *, * FROM patients ORDER BY 14",
    "SELECT p.*, p.* FROM patients p GROUP BY 10",
    "SELECT DISTINCT ON (12) *, * FROM patients",
    "SELECT sex, *, sex, * FROM patients ORDER BY 16",
    "SELECT p.*, a.*, a.* FROM patients p JOIN admissions a ON a.patient_id = p.patient_id ORDER BY 23",
    "SELECT full_name FROM patients WHERE EXISTS (SELECT *, * FROM admissions GROUP BY 16)",
    "SELECT s.sex FROM (SELECT * FROM patients ORDER BY 7) s GROUP BY 1",
    "SELECT sum(value) OVER (ORDER BY 1), sex FROM patients NATURAL JOIN lab_panels"
    " ORDER BY sum(value) OVER (ORDER BY 9)",  # in a window, a number is no position
    'SELECT "sum"(value), SUM(value), Sum(value), "extract"(year FROM max(taken_at)) FROM lab_panels',
    'SELECT value AS "Sum", sex AS "\u015eehir" FROM patients NATURAL JOIN lab_panels',
    # A name that is a type elsewhere is still a name.
    "SELECT value AS number, unit string, 'x' AS text FROM lab_panels",
    "SELECT number + 1, string || 'x', s.number FROM"
    " (SELECT value AS number, unit AS string FROM lab_panels) s WHERE number > 1 ORDER BY string",
    # Derived tables within the nesting limit.
    _nested(2, TEN_TIMES),
    "SELECT q.diagnosis, q.n, q.days FROM (SELECT s.diagnosis, s.n, s.days / s.n AS days FROM"
    " (SELECT diagnosis, count(*) AS n, sum(readmitted_30d::integer) AS days FROM admissions"
    " WHERE admit_date > date '2024-01-01' GROUP BY diagnosis) s WHERE s.n > 1 AND s.days > 0) q"
    " JOIN (SELECT diagnosis, max(admit_date) AS last FROM admissions GROUP BY diagnosis) r"
    " ON r.diagnosis = q.diagnosis ORDER BY q.n DESC, r.last",
]


def _inside_tenant_subquery(table, tenant):
    select = table.parent_select
    condition = select.args.get("where") and select.args["where"].this
    return (
        isinstance(select.parent, exp.Subquery)
        and isinstance(condition, exp.EQ)
        and isinstance(condition.this, exp.Column)
        and condition.this.name == "tenant_id"
        and not condition.this.table
        and condition.expression == exp.Literal.string(tenant)
    )


@pytest.mark.parametrize("sql", ACCEPTED)
def test_accepted_sql_is_filtered_and_limited(sql):
    out = guard_sql(sql, "Clinic_A")
    tree = sqlglot.parse_one(out, read="postgres")
    tables = list(tree.find_all(exp.Table))
    assert tables and all(_inside_tenant_subquery(t, "Clinic_A") for t in tables)
    assert tree.args["limit"].expression.this == "100"
    # Quoted, a name such as user or current_role can only be a column, never a keyword function.
    assert all(identifier.quoted for identifier in tree.find_all(exp.Identifier))


def _subqueries(out):
    return list(sqlglot.parse_one(out, read="postgres").find_all(exp.Subquery))


def test_every_table_reference_wrapped_with_its_alias():
    out = guard_sql(
        "SELECT a.full_name FROM patients a JOIN patients b ON a.patient_id = b.patient_id", "Clinic_A"
    )
    assert sorted(s.alias for s in _subqueries(out)) == ["a", "b"]
    assert sqlglot.parse_one(out, read="postgres").expressions[0].table == "a"
    assert [s.alias for s in _subqueries(guard_sql("SELECT full_name FROM PATIENTS", "Clinic_A"))] == [
        "patients"
    ]


def test_parenthesized_join_keeps_both_tables_filtered():
    sql = "SELECT p.full_name, a.diagnosis FROM (patients p JOIN admissions a ON a.patient_id = p.patient_id)"
    tree = sqlglot.parse_one(guard_sql(sql, "Clinic_A"), read="postgres")
    tables = list(tree.find_all(exp.Table))
    assert sorted(t.name for t in tables) == ["admissions", "patients"]
    assert all(_inside_tenant_subquery(t, "Clinic_A") for t in tables)


def _string_literals(out, value):
    tree = sqlglot.parse_one(out, read="postgres")
    return [lit for lit in tree.find_all(exp.Literal) if lit.is_string and lit.this == value]


@pytest.mark.parametrize(
    ("name", "written"),
    [
        ("int", "INT"),
        ("int4", "INT"),
        ("int8", "BIGINT"),
        ("bool", "BOOLEAN"),
        ("decimal", "DECIMAL"),
        ("decimal(10, 2)", "DECIMAL(10, 2)"),
        ("dec(5)", "DECIMAL(5)"),
        ("float", "DOUBLE PRECISION"),
        ("float(24)", "FLOAT(24)"),
        ("float4", "REAL"),
        ("float8", "DOUBLE PRECISION"),
        ("DOUBLE   Precision", "DOUBLE PRECISION"),
        ("character varying(5)", "VARCHAR(5)"),
        ("char varying", "VARCHAR"),
        ("timestamp without time zone", "TIMESTAMP"),
        ("timestamp ( 3 ) WITHOUT TIME ZONE", "TIMESTAMP(3)"),
    ],
)
def test_postgres_spellings_of_the_cast_types(name, written):
    for cast in (f"CAST(unit AS {name})", f"unit::{name}"):
        assert f'CAST("unit" AS {written})' in guard_sql(f"SELECT {cast} FROM lab_panels", "Clinic_A")
    assert f"CAST('1' AS {written})" in guard_sql(f"SELECT {name} '1'", "Clinic_A")


def test_tenant_literal_is_the_callers():
    out = guard_sql("SELECT * FROM patients WHERE tenant_id = 'Clinic_A' OR 1=1", "Clinic_B")
    tree = sqlglot.parse_one(out, read="postgres")
    assert all(_inside_tenant_subquery(t, "Clinic_B") for t in tree.find_all(exp.Table))
    assert len(_string_literals(out, "Clinic_A")) == 1  # the one the input wrote
    assert not _string_literals(guard_sql("SELECT full_name FROM patients", "Clinic_B"), "Clinic_A")


def test_comments_are_not_carried_into_the_statement():
    out = guard_sql("-- note */ x\nSELECT full_name /* y */ FROM patients -- z", "Clinic_A")
    assert "--" not in out and "/*" not in out and "note" not in out


@pytest.mark.parametrize(
    ("tail", "limit"),
    [
        ("LIMIT ALL", 100),
        ("LIMIT 1000", 100),
        ("LIMIT 101", 100),
        ("LIMIT 100", 100),
        ("LIMIT 99", 99),
        ("LIMIT 5", 5),
        ("LIMIT $1", 100),
        ("LIMIT 5.5", 100),
        ("FETCH FIRST 500 ROWS ONLY", 100),
        ("FETCH FIRST 5 ROWS WITH TIES", 5),
        ("FETCH FIRST ROW ONLY", 1),
        ("", 100),
    ],
)
def test_limit_forms(tail, limit):
    tree = sqlglot.parse_one(guard_sql(f"SELECT full_name FROM patients {tail}", "Clinic_A"), read="postgres")
    assert isinstance(tree.args["limit"], exp.Limit)
    assert tree.args["limit"].expression.this == str(limit)


def test_subquery_limit_is_left_alone():
    sql = "SELECT * FROM patients WHERE patient_id IN (SELECT patient_id FROM admissions LIMIT 3)"
    tree = sqlglot.parse_one(guard_sql(sql, "Clinic_A"), read="postgres")
    inner = tree.find(exp.In).args["query"].this
    assert tree.args["limit"].expression.this == "100"
    assert inner.args["limit"].expression.this == "3"


def test_function_and_cast_allow_lists_are_exact():
    assert ROW_LIMIT == 100
    assert ALLOWED_FUNCTIONS == frozenset(
        {"count", "sum", "avg", "min", "max", "round", "coalesce", "date_trunc", "extract", "lower", "upper"}
    )
    assert ALLOWED_CAST_TYPES == frozenset(
        {
            "integer",
            "bigint",
            "numeric",
            "real",
            "double precision",
            "text",
            "varchar",
            "date",
            "timestamp",
            "boolean",
        }
    )


def test_syntax_allow_list_is_exact():
    clauses = (
        "Select Distinct From Join Table Subquery TableAlias Where Group Having Order Ordered Limit Offset"
        " Fetch LimitOptions"
    )
    values = "Alias Column Identifier Star Literal RawString UnicodeString Boolean Null Var"
    expressions = (
        "And Or EQ NEQ GT GTE LT LTE NullSafeEQ NullSafeNEQ Escape Add Sub Mul Mod Not Neg Paren Exists Any"
        " All Like ILike Is Div DPipe Between In Tuple Case If Cast DataType DataTypeParam"
    )
    functions = (
        "Count Sum Avg Min Max Round Coalesce TimestampTrunc Extract Lower Upper Filter Window WindowSpec"
    )
    names = f"{clauses} {values} {expressions} {functions}".split()
    assert ALLOWED_NODES == frozenset(getattr(exp, name) for name in names)
