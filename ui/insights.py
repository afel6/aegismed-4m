"""The insights panel: ask a question about the selected clinic's records and see the answer as a chart or a
table, with the read-only query that produced it."""

from typing import Any

import pandas as pd
import streamlit as st

from src.core.schemas import Mode, SQLChartResponse, TenantID
from ui.api_client import ApiError
from ui.common import EMPTY_QUESTION_LINE, build_client, fetch, save, saved, show_problem, without_images

INTRO_LINE = (
    "Ask about this clinic's records. AegisMed writes a read-only query that sees only this clinic's rows."
)
INSIGHT_EXAMPLES = (
    "How many admissions per month in 2026?",
    "What are the five most common diagnoses?",
    "What is the average length of stay by diagnosis?",
)
CHART_FONT_PX = 16  # chart text keeps the page's 16px minimum
CHART_TEXT_COLOR = "#46585C"  # the page's secondary text colour, AA contrast on white
CHART_TEXT = {"labelFontSize": CHART_FONT_PX, "titleFontSize": CHART_FONT_PX, "labelColor": CHART_TEXT_COLOR}
CHART_CONFIG = {"axis": CHART_TEXT, "legend": CHART_TEXT}
PIE_SPEC = {
    "mark": {"type": "arc", "tooltip": True},
    "encoding": {
        "theta": {"field": "value", "type": "quantitative"},
        "color": {"field": "label", "type": "nominal", "sort": None},
    },
    "config": CHART_CONFIG,
}


BAR_STEP_PX = 30  # the height of one category's band
LABEL_LIMIT_PX = 320  # long diagnosis names stay readable before they are cut


def bar_spec(series: int) -> dict[str, Any]:
    """Horizontal bars, one band per label in the reply's order, whole labels, a legend only for 2+ series."""
    encoding: dict[str, Any] = {
        "y": {
            "field": "label",
            "type": "nominal",
            "sort": None,
            "title": None,
            "axis": {"labelLimit": LABEL_LIMIT_PX},
        },
        "x": {"field": "value", "type": "quantitative", "title": None},
    }
    if series > 1:
        encoding |= {
            "color": {"field": "series", "type": "nominal", "title": None},
            "yOffset": {"field": "series"},
        }
    return {
        "mark": {"type": "bar", "tooltip": True},
        "height": {"step": BAR_STEP_PX},
        "encoding": encoding,
        "config": CHART_CONFIG,
    }


def line_spec(series: int) -> dict[str, Any]:
    """One line over the labels in the reply's order; a colour and a legend per series only for 2+ series."""
    encoding: dict[str, Any] = {
        "x": {"field": "label", "type": "ordinal", "sort": None, "title": None},
        "y": {"field": "value", "type": "quantitative", "title": None},
    }
    if series > 1:
        encoding["color"] = {"field": "series", "type": "nominal", "title": None}
    mark = {"type": "line", "point": True, "tooltip": True}
    return {"mark": mark, "encoding": encoding, "config": CHART_CONFIG}


def long_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per label and series, the shape a Vega-Lite bar chart reads."""
    rows = [
        {"label": label, "series": series, "value": value}
        for series in frame.columns
        for label, value in frame[series].items()
    ]
    return pd.DataFrame(rows, columns=["label", "series", "value"])


def use_example(example: str) -> None:
    """Callback of an example chip: fills the question box and runs it in the run that follows, for the clinic
    selected then."""
    st.session_state["sql_question"] = example
    st.session_state["sql_pending"] = True


def render_insights_panel(tenant: TenantID, mode: Mode) -> None:
    st.caption(INTRO_LINE)
    with st.container(key="insight_examples", horizontal=True, gap="small"):
        for index, example in enumerate(INSIGHT_EXAMPLES):
            st.button(
                example,
                key=f"insight_{index}",
                type="secondary",
                on_click=use_example,
                args=(example,),
            )
    question = st.text_input(
        "Question about your clinic's data", key="sql_question", placeholder=INSIGHT_EXAMPLES[0]
    )
    clicked = st.button("Show", key="sql_run", type="primary", icon=":material/insights:")
    pending = st.session_state.pop("sql_pending", False)
    if clicked or pending:
        run_sql_question(tenant, mode, question)
    elif (result := saved("sql", tenant)) is not None:
        render_sql_result(result)


def run_sql_question(tenant: TenantID, mode: Mode, question: str) -> None:
    if not question.strip():
        st.warning(EMPTY_QUESTION_LINE, icon=":material/edit:")
        return
    try:
        with st.spinner("Writing and running the query…"):
            result = fetch(tenant, lambda: build_client(tenant, mode).sql(question.strip()))
    except ApiError as error:
        show_problem(tenant, error)
        return
    save("sql", tenant, result)
    render_sql_result(result)


def render_sql_result(result: SQLChartResponse) -> None:
    """The chart (bar, line or pie), the rows (a table when there is no chart) and the statement that ran."""
    st.markdown(f"##### {without_images(result.question)}", anchors=False)
    frame = chart_frame(result)
    if frame is not None and result.chart_type == "bar":
        st.vega_lite_chart(long_frame(frame), bar_spec(len(frame.columns)))
    elif frame is not None and result.chart_type == "line":
        st.vega_lite_chart(long_frame(frame), line_spec(len(frame.columns)))
    elif frame is not None and result.chart_type == "pie":
        st.vega_lite_chart(pd.DataFrame({"label": frame.index, "value": frame.iloc[:, 0]}), PIE_SPEC)
    if not result.rows:
        st.info("The query returned no rows. Try a wider date range or another question.")
    elif frame is None or result.chart_type == "table":
        st.dataframe(result.rows, hide_index=True)
    else:
        with st.expander(f"Rows ({len(result.rows)})"):
            st.dataframe(result.rows, hide_index=True)
    with st.expander("The query behind this result"):
        st.code(result.sql_executed, language="sql", wrap_lines=True)


def chart_frame(result: SQLChartResponse) -> pd.DataFrame | None:
    """The chart's data, one column per dataset, indexed by label; None when there is nothing to chart."""
    if result.chart_type == "table" or not result.labels or not result.datasets:
        return None
    if any(len(dataset.data) != len(result.labels) for dataset in result.datasets):
        return None
    columns = {dataset.label: dataset.data for dataset in result.datasets}
    return pd.DataFrame(columns, index=result.labels)
