"""The SQL guard refuses what is too large to be a clinician's question, before anything slow reads it."""

import json
import subprocess
import sys
from bisect import bisect_left
from functools import partial
from pathlib import Path

import pytest
from test_safe_sql import TEN_TIMES, _nested

from src.core import safe_sql
from src.core.errors import UnsafeSQLError
from src.core.safe_sql import guard_sql
from src.core.sql_parser import SelectParser

TOO_LONG = "longer than 2000 characters"
TOO_MANY_TOKENS = "more than 600 words and symbols"
BRACKETS_TOO_DEEP = "brackets of the query are nested too deeply"
NUMBER_REFUSED = "number that is too long or in exponent form"
NUMBER_FORM_REFUSED = "number with a separator, a prefix or a letter"
TOO_MANY_SELECTS = "more than 6 SELECTs"
DERIVED_TOO_DEEP = "more than 2 subqueries in FROM"


def _text_of(chars):
    sql = "SELECT '' FROM patients"
    return sql.replace("''", f"'{'a' * (chars - len(sql))}'")


def _tokens(count):
    """SELECT 1,1,...,1 FROM patients; DISTINCT is one token more."""
    values = ",".join("1" * ((count - 2) // 2))
    return f"SELECT {'DISTINCT ' if count % 2 else ''}{values} FROM patients"


def _brackets(depth):
    return f"SELECT {'(' * depth}1{')' * depth} FROM patients"


def _selects(count):
    return "SELECT 1" + ",(SELECT sex FROM patients LIMIT 1)" * (count - 1) + " FROM patients"


def _number(text):
    return f"SELECT {text} AS n FROM patients"


def test_the_limits():
    limits = (
        safe_sql.MAX_SQL_CHARS,
        safe_sql.MAX_BRACKET_DEPTH,
        safe_sql.MAX_TOKENS,
        safe_sql.MAX_NUMBER_DIGITS,
        safe_sql.MAX_SELECTS,
        safe_sql.MAX_DERIVED_DEPTH,
    )
    assert limits == (2000, 10, 600, 30, 6, 2)


@pytest.mark.parametrize(
    "sql",
    [
        _text_of(2000),
        _tokens(600),
        _brackets(10),
        _selects(6),
        _nested(2, TEN_TIMES),
        # Each of two joined subqueries starts from the FROM they stand in.
        f"SELECT a.x FROM ({_nested(1, 's.x')}) a JOIN ({_nested(1, 's.x')}) b ON a.x = b.x",
        # Brackets that follow each other are not nested, and those in a string or a comment do not count.
        "SELECT " + "||".join(["(sex)"] * 40) + " FROM patients",
        f"SELECT '{'(' * 30}' FROM patients -- {'(' * 30}",
        _number("9" * 30),
        _number("9" * 15 + "." + "9" * 15),
        _number("'1e400'"),
        _number(f"'{'9' * 31}'"),
        # A number that ends before the next word, and a digit inside a name, a string or a comment.
        "SELECT value > 1000 FROM lab_panels",
        "SELECT 1000 AS _000, 17 o17, 1/**/a FROM patients",
        'SELECT sex AS a1_0, sex AS "0x1F", sex AS "1_000" FROM patients -- 1_000',
        "SELECT '1_000', '0x1F', 1.5, 1., .5, 1+1 FROM patients WHERE 1=1",
    ],
)
def test_the_largest_statement_is_accepted(sql):
    assert guard_sql(sql, "Clinic_A")


@pytest.mark.parametrize(
    ("sql", "sentence"),
    [
        (_text_of(2001), TOO_LONG),
        ("SELECT full_name FROM patients" + " " * 2000, TOO_LONG),
        ("-- " + "x" * 2000 + "\nSELECT full_name FROM patients", TOO_LONG),
        ("'" + "x" * 2000, TOO_LONG),  # the length is checked before the text is read at all
        (_tokens(601), TOO_MANY_TOKENS),
        ("1 " * 601, TOO_MANY_TOKENS),
        (_brackets(11), BRACKETS_TOO_DEEP),
        ("SELECT " + "[" * 11, BRACKETS_TOO_DEEP),
        ("SELECT " + "{" * 11, BRACKETS_TOO_DEEP),
        ("SELECT " + "(" * 4 + "[" * 4 + "{" * 3, BRACKETS_TOO_DEEP),
        (") " * 5 + "(" * 11, BRACKETS_TOO_DEEP),  # a bracket that closes nothing makes no room
        (_selects(7), TOO_MANY_SELECTS),
        ("SELECT 1 FROM patients WHERE sex IN (" + "SELECT sex FROM patients UNION " * 6 + "SELECT sex)",)
        + (TOO_MANY_SELECTS,),
        (_nested(3, "s.x"), DERIVED_TOO_DEEP),
        (f"SELECT 1 FROM patients JOIN ({_nested(2, 's.x')}) t ON true", DERIVED_TOO_DEEP),
        (f"SELECT 1 FROM ((({_nested(2, 's.x')})) t CROSS JOIN admissions)", DERIVED_TOO_DEEP),
        (f"SELECT t.y FROM (SELECT ({_nested(2, 's.x')} LIMIT 1) AS y) t", DERIVED_TOO_DEEP),
        *[(_number(n), NUMBER_REFUSED) for n in ("1e400", "1E400", "1e-5", "1e+5", "1.5e3", ".5e3", "1.e5")],
        (_number("1e"), NUMBER_REFUSED),
        (_number("1e1_0"), NUMBER_REFUSED),
        (_number("9" * 31), NUMBER_REFUSED),
        (_number("9" * 16 + "." + "9" * 15), NUMBER_REFUSED),
        ("SELECT full_name FROM patients LIMIT 1e2", NUMBER_REFUSED),
        *[(_number(n), NUMBER_FORM_REFUSED) for n in "1_000 1_000.5 1.5_0 .5_0 1_ 0x1F 0X1f 0x1_F".split()],
        *[
            (_number(n), NUMBER_FORM_REFUSED)
            for n in "0o17 0O17 0b11 0B11 0x 0xg 0b2 0o 5d 1.x 1\u00e9 1\u0663".split()
        ],
        *[(f"SELECT {n}", NUMBER_FORM_REFUSED) for n in ("1_000", "0x1F", "0o17", "0b11", "1abc")],
        ("SELECT value FROM lab_panels WHERE value > 1_000", NUMBER_FORM_REFUSED),
        ("SELECT sex AS 0x FROM patients", NUMBER_FORM_REFUSED),
        ("SELECT full_name FROM patients LIMIT 1_0", NUMBER_FORM_REFUSED),
        ("SELECT full_name FROM patients LIMIT 5OFFSET 2", NUMBER_FORM_REFUSED),
        ("SELECT 1FROM patients", NUMBER_FORM_REFUSED),
    ],
)
def test_a_statement_past_a_limit_is_refused_with_its_own_sentence(sql, sentence):
    with pytest.raises(UnsafeSQLError, match=sentence):
        guard_sql(sql, "Clinic_A")


def _lab(condition):
    return f"SELECT value FROM lab_panels WHERE {condition}"


NUMERIC_TYPES = ("integer", "int8", "numeric", "numeric(10, 2)", "real", "double precision", "float4")
LONG_TEXT = "Chronic obstructive pulmonary disease with exacerbation"


@pytest.mark.parametrize(
    "sql",
    [
        *[f"SELECT '5'::{name}, CAST('{'9' * 30}' AS {name}) FROM patients" for name in NUMERIC_TYPES],
        "SELECT CAST('2026-01-01' AS date), '1e5'::text, 'true'::boolean, '1e131071' FROM patients",
        f"SELECT '{'9' * 31}'::text, ('1e' || '5')::varchar, '{LONG_TEXT}' || sex FROM patients",
        "SELECT ('1' || '2')::integer, ('-1.5' || value)::numeric, (sex || phone)::bigint FROM lab_panels"
        " NATURAL JOIN patients",
        # A number that is written out has a limit of its own.
        f"SELECT ({'9' * 15}.{'9' * 15})::numeric FROM patients",
        _lab(f"value > {'9' * 15}.{'9' * 15}"),
        "SELECT s.v1e5 FROM (SELECT value AS v1e5 FROM lab_panels) s WHERE s.v1e5 > 5 AND 1 < s.v1e5",
        "SELECT '0xE'::integer FROM patients",  # a hexadecimal number to Postgres, no exponent
        # What a number is made from is not its text.
        f"SELECT round(avg(CASE WHEN diagnosis = '{LONG_TEXT}' THEN 1 END)::numeric, 2) FROM admissions",
        f"SELECT (SELECT count(*) FROM admissions WHERE diagnosis = '{LONG_TEXT}')::integer FROM patients",
        # Text beside text, a date or a truth value.
        f"SELECT 1 FROM admissions WHERE diagnosis = '{LONG_TEXT}' AND lower(diagnosis) <> '{LONG_TEXT}'",
        "SELECT 1 FROM admissions WHERE diagnosis_code IN ('1E50', '1E51.0') OR diagnosis_code >= '1E5'",
        f"SELECT 1 FROM lab_panels HAVING max(test_name) = '{LONG_TEXT}' OR coalesce(max(unit), '') = '1E5'",
        f"SELECT CASE test_name WHEN '{LONG_TEXT}' THEN 1 END FROM lab_panels",
        "SELECT admit_date::timestamp - '1 week', readmitted_30d = 'true' FROM admissions"
        f" WHERE admit_date + 1 > '2026-01-01' AND admit_date > '{'0' * 21}2026-01-01'",
        "SELECT 1 FROM admissions WHERE admit_date + 1 > '2026-01-01T00:00:00.000000+00:00'",
        f"SELECT 1 FROM lab_panels WHERE (value, test_name) = (5, '{LONG_TEXT}')"
        f" AND (test_name, value) IN (('{LONG_TEXT}', 1))",
        f"SELECT 1 FROM lab_panels HAVING count(*) FILTER (WHERE test_name = '{LONG_TEXT}') > 5",
        # Short plain text beside a number.
        "SELECT value * '2', 1 + '1', count(*) / '2' FROM lab_panels",
        _lab(f"value > '100' AND value < '{'9' * 30}' AND value IN ('1', '2') AND value BETWEEN '1' AND '9'"),
        _lab("value = ANY('{1,2}') AND (value, unit) = ('1', '1e5') AND CASE value WHEN '5' THEN true END"),
    ],
)
def test_short_text_may_stand_for_a_number(sql):
    assert guard_sql(sql, "Clinic_A")


@pytest.mark.parametrize(
    "text", ["1e5", "1E5", "-1.5e+3", "1.e-5", ".5e3", "1_0e1_0", "9" * 31, " " * 30 + "1"]
)
@pytest.mark.parametrize(
    "use",
    [
        *[f"CAST('{{}}' AS {name})" for name in NUMERIC_TYPES],
        "'{}'::numeric::text",
        "numeric '{}'",
        "$${}$$::numeric",
        "U&'{}'::numeric",
        "(('{}'))::integer",
        "'{}'::text::numeric",
        "CAST(CAST('{}' AS varchar(50)) AS real)",
        "('{}' || '')::numeric",
        "('' || '' || ('{}'::text))::numeric",
        "1 + '{}'",
        "'{}' - 1",
        "1.5 * ('{}')",
        "value / '{}'",
        "(value + 1) % '{}'",
        "1::bigint * '{}'",
        "1 = '{}'",
        "'{}' <> 1",
        "-1 < '{}'",
        "value <= $${}$$",
        "U&'{}' > value",
        "value * 2 >= '{}'",
        "value / 2 = '{}'",
        "value % 2 = '{}'",
        "1 + '5' < '{}'",
        "-value < '{}'",
        "count(*) > '{}'",
        "max(value) < '{}'",
        "min(value) < '{}'",
        "avg(value) < '{}'",
        "coalesce(value, 0) < '{}'",
        "sum(value) OVER () < '{}'",
        "count(*) FILTER (WHERE true) < '{}'",
        "extract(year FROM taken_at) = '{}'",
        "round(avg(value)) IS DISTINCT FROM '{}'",
        "1 IS NOT DISTINCT FROM '{}'",
        "value BETWEEN '{}' AND '9'",
        "1 NOT BETWEEN 0 AND '{}'",
        "value IN ('1', '{}')",
        "'{}' NOT IN (1)",
        "'2' IN ('{}', 1.0)",
        "1 = ANY('{}')",
        "(unit, value) = ('a', '{}')",
        "(1, 'a') IN (('2', 'a'), ('{}', 'a'))",
        "CASE 1 WHEN 2 THEN true WHEN '{}' THEN false END",
        "CASE '{}' WHEN 2 THEN true END",
    ],
)
def test_long_or_exponent_text_does_not_stand_for_a_number(use, text):
    with pytest.raises(UnsafeSQLError, match=NUMBER_REFUSED):
        guard_sql(f"SELECT {use.format(text)} FROM lab_panels", "Clinic_A")


@pytest.mark.parametrize(
    "parts",
    [
        "'1e' || '131071'",
        "'1' || 'e131071'",
        "'1' || ('E' || '5')",
        "'1' || 'e'::text || '5'",
        "'1e' || 131071",
        "1 || 'e5'",
        "'1e' || unit",
        "value || 'e5'",
        "value || 'e' || value",
        "'1e-' || lower(unit)",
        f"'{'9' * 20}' || '{'9' * 11}'",
        f"'{'9' * 20}' || {'9' * 11}",
        "U&'1\\0065' || '5'",
    ],
)
def test_text_put_together_does_not_make_a_long_number(parts):
    with pytest.raises(UnsafeSQLError, match=NUMBER_REFUSED):
        guard_sql(f"SELECT ({parts})::numeric FROM lab_panels", "Clinic_A")


# The letter may be spelled as its code.
@pytest.mark.parametrize("use", ["U&'1\\00655'::numeric", "1 = U&'1\\+0000655'", "value * U&'1\\00455'"])
def test_an_escaped_exponent_does_not_stand_for_a_number(use):
    with pytest.raises(UnsafeSQLError, match=NUMBER_REFUSED):
        guard_sql(f"SELECT {use} FROM lab_panels", "Clinic_A")


@pytest.mark.parametrize("sql", [_text_of(2001), _tokens(601), _brackets(11), _number("1e400")])
def test_the_parser_never_sees_a_statement_that_is_too_large(monkeypatch, sql):
    monkeypatch.setattr(SelectParser, "parse", lambda *args: pytest.fail("parsed"))
    with pytest.raises(UnsafeSQLError):
        guard_sql(sql, "Clinic_A")


def _fits(sql):
    try:
        safe_sql._small_tokens(sql)
    except UnsafeSQLError:
        return False
    return True


def _widest(make):
    """`make` of the largest count whose statement the parser still gets to see."""
    return make(bisect_left(range(1, 1000), True, key=lambda count: not _fits(make(count))))


def _list(term, count):
    return ",".join([term] * count)


def _sum(term, count):
    return "||".join([term] * count)


def _nests(opening, closing, levels=10, start="SELECT ", term="x", join=_list):
    """`opening` in itself `levels` times, around as much as fits."""
    return _widest(lambda n: start + opening * levels + join(term, n) + closing * levels)


def _growing(innermost, column="s.x", tail=""):
    """Two nested subqueries in FROM and the SELECT around them, each naming a column as often as fits."""

    def make(n):
        sql = innermost(n)
        for _ in range(2):
            sql = f"SELECT {_sum(column, n)} AS x FROM ({sql}) s{tail}"
        return sql

    return _widest(make)


def _many_tables(join, columns="1"):
    return _widest(
        lambda n: f"SELECT {columns} FROM patients p" + "".join(join.format(f"j{i}") for i in range(n))
    )


def _scalars(levels):
    def make(n):
        sql = "SELECT sex FROM patients GROUP BY " + _list("1", n)
        for _ in range(levels):
            sql = f"SELECT ({sql}) GROUP BY {_list('1', n)}"
        return sql

    return _widest(make)


def _cases(innermost, condition, then):
    """A condition in itself without a bracket; deeper, sqlglot's reader runs out of levels."""
    sql = innermost
    for _ in range(40):
        sql = f"CASE WHEN {sql} {condition} THEN {then} END"
    return f"SELECT {sql} FROM patients"


TYPE_NAMES = "varchar numeric text json struct enum object union regclass vector".split()


def _nested_calls():
    for name in TYPE_NAMES:
        yield f"{name}(", _nests(f"{name}(", ")")
        yield f"{name}( of a sum", _nests(f"{name}(", ")", term="1", join=_sum)
        for clause in ("WHERE", "GROUP BY", "ORDER BY"):
            yield f"{clause} {name}(", _nests(f"{name}(", ")", start=f"SELECT 1 FROM patients {clause} ")
        yield f"FROM {name}(", _nests(f"{name}(", ")", start="SELECT 1 FROM ")
    yield "two types", _nests("timestamp(date(", "))", levels=5)
    for name in ("int[", "array["):
        yield name, _nests(name, "]")
    for name in ("struct<", "array<", "object<"):  # deeper, sqlglot's reader runs out of levels
        yield name, f"SELECT {name * 40}int{'>' * 40}"
    for clause in ("LIMIT", "OFFSET"):
        yield clause, _nests(f"SELECT now() {clause} (", ")", start="", term="1", join=_sum)
    yield "distinct", _nests("count(DISTINCT 1, ", ")")


def _long_lists():
    yield (
        "alias chain",
        _widest(
            lambda n: (
                "SELECT sex AS a0" + "".join(f",a{i}||a{i} AS a{i + 1}" for i in range(n)) + " FROM patients"
            )
        ),
    )
    yield "or", _widest(lambda n: "SELECT 1 FROM patients WHERE " + " OR ".join(["sex='a'"] * n))
    yield "sum", _widest(lambda n: f"SELECT {_sum('sex', n)} FROM patients")


def _joins():
    """Joins without a condition, with one, and over USING."""
    yield "join", _many_tables(" JOIN patients")
    yield "join with aliases", _many_tables(" JOIN patients {}")
    yield "join on", _many_tables(" JOIN patients {0} ON {0}.sex=p.sex")
    yield "comma", _many_tables(",patients {}")
    yield "using", _many_tables(" JOIN patients {} USING(sex)", columns="sex")
    yield (
        "using the same name",
        _widest(lambda n: f"SELECT 1 FROM patients p JOIN patients q USING({_list('sex', n)})"),
    )


def _growing_tables():
    """Subqueries in FROM whose columns multiply."""
    yield "grow", _growing(lambda n: f"SELECT {_sum('sex', n)} AS x FROM patients")
    yield "grow apart", _growing(lambda n: f"SELECT {_sum('sex', n)} AS x FROM patients", tail=" OFFSET 0")
    yield "grow constants", _growing(lambda n: f"SELECT {'+'.join(['1'] * n)} AS x")
    yield "grow a number", _growing(lambda n: f"SELECT {'*'.join(['9' * 30] * n)} AS x")
    for text in ("'1e131071'::numeric::text", "('1e'||'131071')::numeric::text"):
        yield f"grow {text}", _growing(lambda n, text=text: f"SELECT {_sum(text, n)} AS x")
    yield "grow between", _growing(lambda n: "SELECT true AS x", column="s.x BETWEEN false AND true")


def _unread_tables():
    """The same in a subquery that nothing reads."""

    def grown(n, name="x"):
        return f"SELECT {_sum('s.x', n)} AS {name} FROM (SELECT {_sum('sex', n)} AS x FROM patients) s"

    other = "(SELECT sex AS x FROM patients) u"
    yield "grow unread", _widest(lambda n: f"SELECT 1 FROM ({grown(n)}) t")
    yield "grow unread, USING", _widest(lambda n: f"SELECT 1 FROM ({grown(n)}) t JOIN {other} USING (x)")
    yield "grow unread, NATURAL", _widest(lambda n: f"SELECT 1 FROM ({grown(n)}) t NATURAL JOIN {other}")
    yield (
        "grow, then a chain of USING",
        _widest(
            lambda n: (
                f"SELECT 1 FROM ({grown(n, 'patient_id')}) t"
                + "".join(f" JOIN patients j{i} USING (patient_id)" for i in range(n))
            )
        ),
    )
    yield "grow in IN", _widest(lambda n: f"SELECT sex FROM patients WHERE sex IN ({grown(n)})")


def _written_again():
    """BETWEEN and IN, which Postgres writes out again for each value."""
    yield "between", "SELECT " + "(" * 10 + "1 BETWEEN 0 AND 2" + ") BETWEEN false AND true" * 10
    yield "between in CASE", _cases("1", "BETWEEN 0 AND 2", "1")
    yield "in, in CASE", _cases("sex", "IN (sex,sex)", "sex")
    yield (
        "in",
        _widest(
            lambda n: (
                f"SELECT {'(' * 9}readmitted_30d{f') IN ({_list("readmitted_30d", n)})' * 9} FROM admissions"
            )
        ),
    )
    short = "FROM (SELECT readmitted_30d x FROM admissions) s"
    yield (
        "in, short name",
        _widest(lambda n: f"SELECT {'(' * 9}x{f') IN ({_list("x", n)})' * 9} {short}"),
    )
    yield (
        "in, rows",
        _widest(lambda n: f"SELECT {'(' * 8}1=1{f', true) IN ({_list("(true, true)", n)})' * 8}"),
    )


def _stars(position=""):
    """Stars, which name all columns of the SELECT's tables again."""
    yield f"stars{position}", _widest(lambda n: f"SELECT {_list('*', n)} FROM patients" + position)
    yield (
        f"stars over names{position}",
        _widest(
            lambda n: (
                f"SELECT {_list('*', n)} FROM (SELECT {','.join(f'1 a{i}' for i in range(n))}) s" + position
            )
        ),
    )
    yield (
        f"stars over using{position}",
        _widest(
            lambda n: (
                f"SELECT {_list('*', n)} FROM patients p"
                + "".join(f" JOIN patients j{i} USING(sex)" for i in range(n // 4 + 1))
                + position
            )
        ),
    )
    yield (
        f"stars over natural joins{position}",
        _widest(
            lambda n: (
                f"SELECT {_list('p.*', n)} FROM patients p"
                + "".join(f" NATURAL JOIN patients j{i}" for i in range(n // 4 + 1))
                + position
            )
        ),
    )


def _positions():
    """Positions, which name a column of the SELECT list again."""
    yield "positions", _widest(lambda n: f"SELECT {_sum('sex', n)} FROM patients GROUP BY {_list('1', n)}")
    yield (
        "stars and positions",
        _widest(
            lambda n: f"SELECT {_list('*', n)} FROM patients ORDER BY {','.join(map(str, range(1, n + 1)))}"
        ),
    )
    for levels in (2, 5):
        yield f"positions in {levels + 1} SELECTs", _scalars(levels)
    once = "SELECT (" * 5, ") GROUP BY 1" * 5
    yield (
        "one position in 6 SELECTs",
        _widest(lambda n: f"{once[0]}SELECT {_sum('sex', n)} FROM patients GROUP BY 1{once[1]}"),
    )


# Statements that take sqlglot long to read, each as large as the limits allow.
SHAPES = (
    _nested_calls,
    _long_lists,
    _joins,
    _growing_tables,
    _unread_tables,
    _written_again,
    _stars,
    partial(_stars, " ORDER BY 2000"),
    _positions,
)


# Processor time, and the best of up to ten runs: other work on the machine can slow a single one down.
TIME_EACH = """
import json, sys, time
from src.core.errors import UnsafeSQLError
from src.core.safe_sql import guard_sql

def seconds(sql):
    started = time.process_time()
    try:
        guard_sql(sql, "Clinic_A")
    except UnsafeSQLError:
        pass
    return time.process_time() - started

times = {}
for name, sql in json.load(sys.stdin):
    print(name, file=sys.stderr, flush=True)
    times[name] = seconds(sql)
    for _ in range(9):
        if times[name] >= 1:
            times[name] = min(times[name], seconds(sql))
print(json.dumps(times))
"""


def test_known_slow_shapes_are_refused_or_answered_within_a_second():
    shapes = [shape for group in SHAPES for shape in group()]
    assert all(_fits(sql) for _, sql in shapes)
    # A process of its own: no timeout inside this one could stop a parser that does not yield.
    done = subprocess.run(
        [sys.executable, "-c", TIME_EACH],
        cwd=Path(__file__).parents[2],
        input=json.dumps(shapes),
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        timeout=180,
    )
    times = json.loads(done.stdout)
    assert len(times) == len(shapes)
    assert {name: seconds for name, seconds in times.items() if seconds >= 1} == {}
