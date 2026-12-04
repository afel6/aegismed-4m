"""Natural-language questions to SQL for one clinic, and the chart that shows the rows.

Owner: M6. What each function must do, and the acceptance tests that check it, are in docs/tasks/M6.md.

The model writes one SELECT from SCHEMA_PROMPT and the question. That text goes to `run_sql` exactly as the
model wrote it: the guard inside `run_sql` judges it, adds the tenant filter and the LIMIT, and runs it under
row-level security. Nothing here filters on a tenant, so one prompt serves both clinics.
"""

import re
from collections import Counter
from collections.abc import Hashable
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from src.core.constants import BIOMARKER_UNITS, SCHEMA_COLUMNS
from src.core.ports import LLMClient, RunSQL
from src.core.safe_sql import ALLOWED_CAST_TYPES, ALLOWED_FUNCTIONS, ROW_LIMIT
from src.core.schemas import ChartDataset, SQLChartResponse, TenantContext

# Postgres types of the columns, shown to the model beside each name. They must match the column types in
# src/data/schema.sql: change both together. A column missing here (one the schema gains later) is still
# listed, with no type, because the list is built from SCHEMA_COLUMNS.
_COLUMN_TYPES = {
    "birth_date": "date",
    "admit_date": "date",
    "discharge_date": "date",
    "taken_at": "date",
    "start_date": "date",
    "readmitted_30d": "boolean",
    "value": "double precision",
}
_TABLE_NOTES = {
    "patients": "one row per patient",
    "admissions": "one row per hospital stay; diagnosis is the name, diagnosis_code the ICD-10 code",
    "lab_panels": "one row per lab result; admission_id is NULL for an outpatient check-up",
    "prescriptions": "one row per drug started at discharge; dose is text",
}


def _schema_lines() -> str:
    lines = []
    for table, columns in SCHEMA_COLUMNS.items():
        typed = ", ".join(f"{c} {_COLUMN_TYPES[c]}" if c in _COLUMN_TYPES else c for c in columns)
        note = _TABLE_NOTES.get(table)
        lines.append(f"- {table}({typed})" + (f" -- {note}" if note else ""))
    return "\n".join(lines)


def _build_schema_prompt() -> str:
    tests = ", ".join(f"'{name}' ({unit})" for name, unit in BIOMARKER_UNITS.items())
    functions = ", ".join(sorted(f.upper() for f in ALLOWED_FUNCTIONS))
    casts = ", ".join(sorted(ALLOWED_CAST_TYPES))
    return f"""You translate a clinician's question into one PostgreSQL query over a hospital database.

Tables (rows are already limited to the asking clinic, so never filter on tenant_id):
{_schema_lines()}

Values: lab_panels.test_name is one of {tests}. patients.sex is 'F' or 'M'.
Join tables on patient_id or admission_id.

Rules:
1. Write exactly one SELECT statement. No WITH, UNION, INSERT, UPDATE, DELETE, DDL or comments.
2. Use only the tables and columns above. Functions allowed: {functions}. Casts allowed: {casts}.
3. Prefer an aggregate result that charts well: one label column and one number column, e.g.
   SELECT diagnosis, COUNT(*) AS admissions FROM admissions GROUP BY diagnosis ORDER BY admissions DESC.
4. Give every computed column a short snake_case alias. Round averages as ROUND(AVG(x)::numeric, 2).
5. For a trend over time group by month: DATE_TRUNC('month', admit_date)::date AS month, ORDER BY month.
6. Match free text case-insensitively, e.g. diagnosis ILIKE '%heart failure%'.
7. Keep results to at most {ROW_LIMIT} rows.
8. Reply with the SQL only, no explanation.

Examples:
Q: How many patients are there by sex?
A: SELECT sex, COUNT(*) AS patients FROM patients GROUP BY sex ORDER BY sex
Q: What is the average HbA1c per diagnosis?
A: SELECT a.diagnosis, ROUND(AVG(l.value)::numeric, 2) AS mean_hba1c FROM lab_panels l JOIN admissions a ON \
l.admission_id = a.admission_id WHERE l.test_name = 'HbA1c' GROUP BY a.diagnosis ORDER BY mean_hba1c DESC
Q: What share of admissions were readmitted within 30 days?
A: SELECT ROUND(AVG(CASE WHEN readmitted_30d THEN 1 ELSE 0 END)::numeric, 3) AS readmission_rate \
FROM admissions"""


# The prompt that tells the model every table and column of SCHEMA_COLUMNS; it names no clinic.
SCHEMA_PROMPT: str = _build_schema_prompt()

# A whole reply that is one fenced block: ``` with an optional language tag, the SQL, a closing ``` line.
_FENCED_REPLY = re.compile(r"```[\w+-]*[ \t]*\r?\n(?P<sql>.*?)\r?\n```[ \t]*(?:\r?\n)?", re.DOTALL)
# A fenced block inside a longer reply (text before or after it).
_FENCED_BLOCK = re.compile(r"^```[\w+-]*[ \t]*\r?\n(?P<sql>.*?)\r?\n```[ \t]*$", re.DOTALL | re.MULTILINE)
_ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")

_TABLE: tuple[str, list[str], list[ChartDataset]] = ("table", [], [])


def nl_to_sql(ctx: TenantContext, question: str, llm: LLMClient) -> str:
    """The model's SQL for question: its reply without the ``` fence lines, the statement text unchanged."""
    reply = llm.chat(
        ctx,
        [{"role": "system", "content": SCHEMA_PROMPT}, {"role": "user", "content": question}],
    )
    return _strip_fence(reply)


def _strip_fence(reply: str) -> str:
    """The text between the fence lines of a fenced reply; any other reply as it is, less outer spaces."""
    whole = _FENCED_REPLY.fullmatch(reply)
    if whole:
        return whole.group("sql")
    inner = _FENCED_BLOCK.search(reply)
    if inner:
        return inner.group("sql")
    return reply.strip()


def build_chart(question: str, rows: list[dict]) -> tuple[str, list[str], list[ChartDataset]]:
    """(chart_type, labels, datasets) for the rows: bar, line or table, by the chart rule of the task card.

    One text column plus one numeric column is a bar chart, or a line chart when every label is an ISO day;
    every other shape is a table. `question` is not needed: the rows alone decide.
    """
    if not rows:
        return _TABLE
    columns = list(rows[0])
    if len(columns) != 2:
        return _TABLE
    numeric = [c for c in columns if all(_is_number(row[c]) for row in rows)]
    textual = [c for c in columns if all(_is_label(row[c]) for row in rows)]
    if len(numeric) != 1 or len(textual) != 1:
        return _TABLE
    (value_column,), (label_column,) = numeric, textual
    labels = [_label(row[label_column]) for row in rows]
    datasets = [ChartDataset(label=value_column, data=[float(row[value_column]) for row in rows])]
    chart_type = "line" if all(_is_iso_day(label) for label in labels) else "bar"
    return chart_type, labels, datasets


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float | Decimal) and not isinstance(value, bool)


def _is_label(value: Any) -> bool:
    """Text, or a Postgres DATE / TIMESTAMP value, which arrives as a date or datetime."""
    return isinstance(value, str | date)


def _label(value: str | date) -> str:
    if isinstance(value, datetime):
        # DATE_TRUNC gives a timestamp; at midnight it stands for a day and is labelled as one.
        return value.date().isoformat() if value.time() == datetime.min.time() else value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return value


def _is_iso_day(label: str) -> bool:
    if not _ISO_DAY.fullmatch(label):
        return False
    try:
        date.fromisoformat(label)
    except ValueError:  # no such day, such as 2026-02-30
        return False
    return True


def answer_sql_question(
    ctx: TenantContext, question: str, llm: LLMClient, run_sql: RunSQL
) -> SQLChartResponse:
    """Asks the model for SQL, runs it through run_sql and charts the rows it returns.

    An UnsafeSQLError from run_sql propagates as it is: no second model call and no other statement.
    """
    sql = nl_to_sql(ctx, question, llm)
    result = run_sql(ctx, sql)
    chart_type, labels, datasets = build_chart(question, result.rows)
    return SQLChartResponse(
        tenant_id=ctx.tenant_id,
        question=question,
        sql_executed=result.sql_executed,
        chart_type=chart_type,
        labels=labels,
        datasets=datasets,
        rows=result.rows,
    )


def execution_match(pred_rows: list[dict], gold_rows: list[dict]) -> bool:
    """True when both results hold the same value tuples the same number of times, in any row order."""
    return _value_tuples(pred_rows) == _value_tuples(gold_rows)


def _value_tuples(rows: list[dict]) -> Counter:
    return Counter(tuple(_hashable(value) for value in row.values()) for row in rows)


def _hashable(value: Any) -> Hashable:
    """The value itself, or its repr for an unhashable value such as a Postgres array (a list)."""
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value
