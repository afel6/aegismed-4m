"""The SQL guard keeps one tenant-filtered, row-limited SELECT over the four clinical tables."""

import pytest
import sqlglot
from sqlglot import exp

from src.core import safe_sql
from src.core.errors import UnsafeSQLError
from src.core.safe_sql import ALLOWED_CAST_TYPES, ALLOWED_FUNCTIONS, ROW_LIMIT, guard_sql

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
    "SELECT 'a'::varchar(\"x\") FROM patients",
    "SELECT 'a'::varchar(5 char) FROM patients",
    'SELECT :"x) FROM patients --" FROM patients',
    "SELECT full_name FROM patients WHERE sex = %s",
    "SELECT sex OPERATOR(pg_catalog.~) sex FROM patients",
    "SELECT U&'a' UESCAPE '(' FROM patients",
    "SELECT full_name FROM patients WHERE full_name = U&'a' UESCAPE '['",
    # A field of a row: any name, and in Postgres a function call as well.
    "SELECT (p).password FROM patients p",
    "SELECT (p).row_to_json FROM patients p",
    "SELECT (s).row_to_json FROM (SELECT full_name FROM patients) s",
    "SELECT (p.*).row_to_json FROM patients p",
    # Columns outside SCHEMA_COLUMNS, also where name resolution is loose.
    "SELECT count(*) FROM patients HAVING count(bogus) > 1",
    "SELECT count(*) FROM patients HAVING count(user) > 0",
    "SELECT full_name FROM patients WHERE current_role = 'aegis_app'",
    "SELECT ctid FROM patients",
    "SELECT diagnosis FROM patients",
    'SELECT "FULL_NAME" FROM patients',
    # Casts to types outside the list.
    "SELECT birth_date::timestamptz FROM patients",
    "SELECT phone::integer[] FROM patients",
    "SELECT full_name FROM patients WHERE birth_date > date '2020-01-01' - interval '1 day'",
    *READER_FAILS,
]


@pytest.mark.parametrize("sql", REFUSED)
def test_refused(sql):
    with pytest.raises(UnsafeSQLError) as info:
        guard_sql(sql, "Clinic_A")
    assert not sql.strip() or sql.strip() not in str(info.value)  # never echoes the statement


def test_too_deep_statement_has_its_own_sentence():
    with pytest.raises(UnsafeSQLError, match="nested too deeply"):
        guard_sql("SELECT " + "(" * 500 + "1" + ")" * 500, "Clinic_A")


# sqlglot's reader, its name resolution and its writer.
SQLGLOT_STEPS = [(safe_sql._Parser, "parse"), (safe_sql, "qualify"), (exp.Select, "sql")]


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
