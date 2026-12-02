"""The SQL guard refuses what is too large to be a clinician's question, before anything slow reads it."""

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
        (_number("9" * 31), NUMBER_REFUSED),
        (_number("9" * 16 + "." + "9" * 15), NUMBER_REFUSED),
        ("SELECT full_name FROM patients LIMIT 1e2", NUMBER_REFUSED),
    ],
)
def test_a_statement_past_a_limit_is_refused_with_its_own_sentence(sql, sentence):
    with pytest.raises(UnsafeSQLError, match=sentence):
        guard_sql(sql, "Clinic_A")


@pytest.mark.parametrize("sql", [_text_of(2001), _tokens(601), _brackets(11), _number("1e400")])
def test_the_parser_never_sees_a_statement_that_is_too_large(monkeypatch, sql):
    monkeypatch.setattr(SelectParser, "parse", lambda *args: pytest.fail("parsed"))
    with pytest.raises(UnsafeSQLError):
        guard_sql(sql, "Clinic_A")
