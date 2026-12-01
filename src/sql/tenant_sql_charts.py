"""Natural-language questions to SQL for one clinic, and the chart that shows the rows.

Owner: M6. What each function must do, and the acceptance tests that check it, are in docs/tasks/M6.md.
"""

from src.core.ports import LLMClient, RunSQL
from src.core.schemas import ChartDataset, SQLChartResponse, TenantContext

# The prompt that tells the model every table and column of SCHEMA_COLUMNS; it names no clinic.
# Empty until M6 writes it.
SCHEMA_PROMPT: str = ""


def nl_to_sql(ctx: TenantContext, question: str, llm: LLMClient) -> str:
    """The model's SQL for question: its reply without the ``` fence lines, the statement text unchanged."""
    raise NotImplementedError("M6: see docs/tasks/M6.md")


def build_chart(question: str, rows: list[dict]) -> tuple[str, list[str], list[ChartDataset]]:
    """(chart_type, labels, datasets) for the rows: bar, line or table, by the chart rule of the task card."""
    raise NotImplementedError("M6: see docs/tasks/M6.md")


def answer_sql_question(
    ctx: TenantContext, question: str, llm: LLMClient, run_sql: RunSQL
) -> SQLChartResponse:
    """Asks the model for SQL, runs it through run_sql and charts the rows it returns."""
    raise NotImplementedError("M6: see docs/tasks/M6.md")


def execution_match(pred_rows: list[dict], gold_rows: list[dict]) -> bool:
    """True when both results hold the same value tuples the same number of times, in any row order."""
    raise NotImplementedError("M6: see docs/tasks/M6.md")
