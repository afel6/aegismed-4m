"""Acceptance tests for M6: clinicians' questions turned into SQL, charts from the rows, and the accuracy set.

The task card is docs/tasks/M6.md. Every test is a strict xfail while tests/acceptance/pending/M6 exists.
"""

import json
import re
from decimal import Decimal
from pathlib import Path

import pytest
import sqlglot
from sqlglot import exp

import src.sql.tenant_sql_charts as sql_charts
from src.core.constants import SCHEMA_COLUMNS, TENANT_NAMES, TENANTS
from src.core.errors import UnsafeSQLError
from src.core.schemas import ChartDataset, SQLChartResponse, SQLResult
from src.sql.tenant_sql_charts import answer_sql_question, build_chart, execution_match, nl_to_sql

pytestmark = pytest.mark.member("M6")

REPO_ROOT = Path(__file__).resolve().parents[2]
QUESTIONS_FILE = REPO_ROOT / "eval" / "data" / "sql_questions.jsonl"
N_QUESTIONS = 20
QUESTION_KEYS = {"id", "tenant_id", "question", "gold_sql"}

QUESTION = "How many admissions per diagnosis?"
SQL = "SELECT diagnosis, COUNT(*) AS admissions FROM admissions GROUP BY diagnosis"
MULTILINE_SQL = "SELECT diagnosis, COUNT(*) AS admissions\nFROM admissions\nGROUP BY diagnosis"
TABLE = ("table", [], [])

# Model replies and the SQL nl_to_sql must return for each: the text between the fence lines, unchanged.
FENCED_REPLIES = [
    (f"```sql\n{SQL}\n```", SQL),
    (f"```\n{SQL}\n```", SQL),
    (f"```SQL\n{SQL}\n```\n", SQL),
    (f"```sql\n{MULTILINE_SQL}\n```", MULTILINE_SQL),
    ("```sql\nSELECT COUNT(*) FROM patients;\n```", "SELECT COUNT(*) FROM patients;"),
    (SQL, SQL),
]


class _RunSQL:
    """Stand-in for the guarded SQL runner: records each call, then returns `result` or raises `error`."""

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def __call__(self, ctx, sql):
        self.calls.append((ctx, sql))
        if self.error is not None:
            raise self.error
        return self.result


def test_fences_stripped(ctx_a, fake_llm):
    for reply, expected in FENCED_REPLIES:
        llm = fake_llm([reply])

        assert nl_to_sql(ctx_a, QUESTION, llm) == expected, reply
        assert len(llm.calls) == 1, reply


def test_schema_prompt_lists_tables_and_no_tenant_literal(ctx_b, fake_llm):
    llm = fake_llm([SQL])
    nl_to_sql(ctx_b, QUESTION, llm)
    prompt = sql_charts.SCHEMA_PROMPT

    (call,) = llm.calls
    contents = [message["content"] for message in call["messages"]]
    assert call["ctx"] == ctx_b
    assert any(prompt in content for content in contents), "SCHEMA_PROMPT is sent to the model as it is"
    assert any(QUESTION in content for content in contents), "the question is sent to the model as given"

    assert isinstance(prompt, str)
    words = set(re.findall(r"\w+", prompt))
    for table, columns in SCHEMA_COLUMNS.items():
        assert table in words, table
        for column in columns:
            assert column in words, (table, column)
    folded = prompt.casefold()
    for literal in (*TENANTS, *TENANT_NAMES.values()):
        assert literal.casefold() not in folded, literal


def test_bar_chart_from_label_value_rows():
    rows = [
        {"diagnosis": "Pneumonia", "admissions": 12},
        {"diagnosis": "Heart failure", "admissions": 5},
        {"diagnosis": "COPD", "admissions": 9},
    ]
    assert build_chart(QUESTION, rows) == (
        "bar",
        ["Pneumonia", "Heart failure", "COPD"],
        [ChartDataset(label="admissions", data=[12.0, 5.0, 9.0])],
    )

    # The numeric column may come first; a Postgres numeric result, such as ROUND(AVG(value)::numeric, 2),
    # arrives as Decimal.
    rows = [{"mean_glucose": Decimal("104.5"), "sex": "F"}, {"mean_glucose": Decimal("98.25"), "sex": "M"}]
    assert build_chart("Mean glucose by sex?", rows) == (
        "bar",
        ["F", "M"],
        [ChartDataset(label="mean_glucose", data=[104.5, 98.25])],
    )

    rows = [{"diagnosis": "Asthma", "admissions": 3}]
    assert build_chart("Admissions for asthma?", rows) == (
        "bar",
        ["Asthma"],
        [ChartDataset(label="admissions", data=[3.0])],
    )


def test_date_labels_give_line_chart():
    days = [
        {"day": "2026-01-01", "admissions": 3},
        {"day": "2026-01-02", "admissions": 5},
        {"day": "2026-01-03", "admissions": 2},
    ]
    assert build_chart("Admissions per day?", days) == (
        "line",
        ["2026-01-01", "2026-01-02", "2026-01-03"],
        [ChartDataset(label="admissions", data=[3.0, 5.0, 2.0])],
    )

    # Every label must parse as a date; one that does not makes it a bar.
    not_all_dates = [*days, {"day": "unknown", "admissions": 1}]
    assert build_chart("Admissions per day?", not_all_dates)[0] == "bar"
    no_such_day = [{"day": "2026-02-28", "admissions": 4}, {"day": "2026-02-30", "admissions": 1}]
    assert build_chart("Admissions per day?", no_such_day) == (
        "bar",
        ["2026-02-28", "2026-02-30"],
        [ChartDataset(label="admissions", data=[4.0, 1.0])],
    )


def test_single_value_is_table():
    assert build_chart("How many patients?", [{"patients": 400}]) == TABLE
    assert build_chart("Mean HbA1c?", [{"mean_hba1c": Decimal("6.1")}]) == TABLE

    # Every other shape that is not one text column plus one numeric column is a table too.
    other_shapes = [
        [],
        [{"patients": 210}, {"patients": 190}],
        [{"diagnosis": "Asthma"}, {"diagnosis": "COPD"}],
        [{"full_name": "Ayşe Yılmaz", "sex": "F"}],
        [{"year": 2025, "admissions": 180}, {"year": 2026, "admissions": 210}],
        [{"diagnosis": "COPD", "admissions": 9, "readmissions": 2}],
    ]
    for rows in other_shapes:
        assert build_chart(QUESTION, rows) == TABLE, rows


def test_unsafe_sql_error_propagates_and_nothing_else_runs(ctx_a, fake_llm):
    llm = fake_llm(["```sql\nSELECT 1; DELETE FROM patients\n```", "SELECT 1"])
    error = UnsafeSQLError("Only one SELECT statement is allowed.")
    run_sql = _RunSQL(error=error)

    with pytest.raises(UnsafeSQLError) as raised:
        answer_sql_question(ctx_a, "Delete every patient", llm, run_sql)

    assert raised.value is error
    assert run_sql.calls == [(ctx_a, "SELECT 1; DELETE FROM patients")], "the guard gets the whole text"
    assert len(llm.calls) == 1, "no second model call after a refusal"


def test_response_uses_sql_executed_from_run_sql(ctx_b, fake_llm):
    executed = f"{SQL} LIMIT 100"
    rows = [{"diagnosis": "Asthma", "admissions": 7}, {"diagnosis": "COPD", "admissions": 4}]
    llm = fake_llm([f"```sql\n{SQL}\n```"])
    run_sql = _RunSQL(result=SQLResult(sql_executed=executed, rows=rows))

    response = answer_sql_question(ctx_b, QUESTION, llm, run_sql)

    assert run_sql.calls == [(ctx_b, SQL)]
    assert response == SQLChartResponse(
        tenant_id="Clinic_B",
        question=QUESTION,
        sql_executed=executed,
        chart_type="bar",
        labels=["Asthma", "COPD"],
        datasets=[ChartDataset(label="admissions", data=[7.0, 4.0])],
        rows=rows,
    )

    # No rows (row-level security hid them all) is a normal answer: an empty table.
    question = "List the patients of Clinic_A"
    executed = "SELECT full_name FROM patients LIMIT 100"
    run_sql = _RunSQL(result=SQLResult(sql_executed=executed, rows=[]))
    response = answer_sql_question(ctx_b, question, fake_llm(["SELECT full_name FROM patients"]), run_sql)
    assert response == SQLChartResponse(
        tenant_id="Clinic_B",
        question=question,
        sql_executed=executed,
        chart_type="table",
        labels=[],
        datasets=[],
        rows=[],
    )


def test_execution_match_order_insensitive():
    gold = [{"diagnosis": "COPD", "admissions": 9}, {"diagnosis": "Pneumonia", "admissions": 12}]
    copd, pneumonia = gold

    assert execution_match([{"dx": "Pneumonia", "n": 12}, {"dx": "COPD", "n": 9}], gold) is True
    assert execution_match(gold, gold) is True
    assert execution_match([], []) is True

    assert execution_match([], gold) is False
    assert execution_match(gold, []) is False
    assert execution_match([copd], gold) is False
    assert execution_match([*gold, copd], gold) is False
    assert execution_match([copd, copd, pneumonia], [copd, pneumonia, pneumonia]) is False
    assert execution_match([{"diagnosis": "COPD", "admissions": 8}, pneumonia], gold) is False
    swapped = [{"admissions": 9, "diagnosis": "COPD"}, {"admissions": 12, "diagnosis": "Pneumonia"}]
    assert execution_match(swapped, gold) is False, "a value tuple keeps the column order"
    assert execution_match([{**copd, "readmissions": 2}, {**pneumonia, "readmissions": 3}], gold) is False


def test_sql_questions_file_has_20_valid_rows():
    lines = QUESTIONS_FILE.read_text(encoding="utf-8").splitlines()

    rows = [json.loads(line) for line in lines]

    assert len(rows) == N_QUESTIONS
    for row in rows:
        assert isinstance(row, dict) and set(row) == QUESTION_KEYS, row
        assert row["tenant_id"] in TENANTS, row
        for key in ("id", "question", "gold_sql"):
            assert isinstance(row[key], str) and row[key].strip(), (key, row)
        statements = sqlglot.parse(row["gold_sql"], read="postgres")
        assert len(statements) == 1 and isinstance(statements[0], exp.Select), row
    ids = [row["id"] for row in rows]
    assert len(set(ids)) == len(ids), "question ids must be unique"
