"""Streamlit UI of AegisMed-4M: tenant switcher, mode toggle, pipeline status bar, lab upload, clinical
Q&A and the SQL explorer.

Owner: M7. What it must show, the widget keys the tests use and the acceptance tests are in docs/tasks/M7.md.

Run it from the repo root, with the gateway at API_URL: python -m streamlit run ui/app.py

Each panel keeps its last result per clinic and shows only the selected clinic's, so switching the clinic
never leaves the other clinic's answer on the page. A reply that holds another clinic's data is not shown.
"""

import os
from typing import Any, get_args

import pandas as pd
import streamlit as st

from src.core.constants import SHARED, TENANT_NAMES, TENANT_PREFIX, TENANTS
from src.core.schemas import (
    ClinicalQueryResponse,
    LabExtractionResult,
    Mode,
    PipelineStepEvent,
    RDLPrognosis,
    SQLChartResponse,
    TenantID,
    Triple,
)
from ui.api_client import ApiClient, ApiError

DEFAULT_API_URL = "http://127.0.0.1:8000"
MODES = get_args(Mode)
MODE_LABELS = {"CLOUD_NIM": "Cloud (NVIDIA NIM)", "AIRGAPPED_LOCAL": "Air-gapped (local Ollama)"}
MODE_NOTES = {
    "CLOUD_NIM": "Clinical questions go to NVIDIA NIM, with personal data removed first. Lab reports and SQL "
    "questions follow the server's own mode.",
    "AIRGAPPED_LOCAL": "Clinical questions go to a local model (Ollama), not to the cloud. Lab reports and "
    "SQL questions follow the server's own mode.",
}
# OCR first, so the default keeps the image on this machine: images are not redacted before a cloud call.
LAB_METHODS = {"OCR_LLM": "OCR, then a language model", "VLM_NIM": "Vision model (NVIDIA NIM, cloud)"}
STATUS_ICONS = {"started": "⏳", "done": "✅", "blocked": "⛔", "error": "❌"}
FLAG_LABELS = {"LOW": "▼ LOW", "NORMAL": "NORMAL", "HIGH": "▲ HIGH"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # the gateway's limit, docs/contracts/api.md
QUESTION_MAX_CHARS = 2000  # the gateway's limit, docs/contracts/api.md
PIE_SPEC = {
    "mark": {"type": "arc", "tooltip": True},
    "encoding": {
        "theta": {"field": "value", "type": "quantitative"},
        "color": {"field": "label", "type": "nominal", "sort": None},
    },
}


def main() -> None:
    st.set_page_config(page_title="AegisMed-4M", page_icon="🩺", layout="wide")
    tenant, mode = render_header()
    qa_tab, lab_tab, sql_tab = st.tabs(["Clinical Q&A", "Lab report", "SQL explorer"])
    with qa_tab:
        render_qa_panel(tenant, mode)
    with lab_tab:
        render_lab_panel(tenant, mode)
    with sql_tab:
        render_sql_panel(tenant, mode)


def render_header() -> tuple[TenantID, Mode]:
    """Title, clinic switcher and mode toggle; returns the clinic and the mode selected now."""
    st.title("AegisMed-4M")
    st.caption("A clinical assistant for two clinics. One clinic's data never reaches the other's answers.")
    clinic_column, mode_column = st.columns(2)
    tenant = clinic_column.selectbox("Clinic", TENANTS, key="tenant", format_func=TENANT_NAMES.__getitem__)
    mode = mode_column.radio(
        "Model mode", MODES, key="mode", horizontal=True, format_func=MODE_LABELS.__getitem__
    )
    mode_column.caption(MODE_NOTES[mode])
    st.info(
        f"Working as **{TENANT_NAMES[tenant]}** (`{tenant}`). Answers use only this clinic's records and the "
        "shared medical literature.",
        icon="🏥",
    )
    st.sidebar.caption(f"Gateway: {gateway_url()}")
    return tenant, mode


def gateway_url() -> str:
    return os.environ.get("API_URL", DEFAULT_API_URL)


def build_client(tenant: TenantID, mode: Mode) -> ApiClient:
    """A client for the clinic and mode selected now. The tests put a fake factory in the session state."""
    factory = st.session_state.get("api_client_factory", ApiClient)
    return factory(gateway_url(), tenant, mode)


def saved(panel: str, tenant: TenantID) -> Any:
    """The panel's last result for this clinic, or None."""
    return st.session_state.setdefault("results", {}).get((panel, tenant))


def save(panel: str, tenant: TenantID, result: Any) -> None:
    st.session_state.setdefault("results", {})[(panel, tenant)] = result


def clinics_in(reply: Any) -> set[str]:
    """Every clinic whose data a reply holds: the tenant_id of the reply and of an answer's steps, risk card
    and SQL result; the scope of its sources and facts (the shared corpus aside); the tenant_id column of
    SQL rows."""
    parts = [reply]
    scopes: list[str] = []
    if isinstance(reply, ClinicalQueryResponse):
        parts += [*reply.events, *(part for part in (reply.prognosis, reply.sql) if part is not None)]
        scopes += [passage.tenant_id for passage in reply.citations]
        scopes += [triple.tenant_scope for triple in reply.triples_used]
    rows = [row for part in parts if isinstance(part, SQLChartResponse) for row in part.rows]
    scopes += [str(row["tenant_id"]) for row in rows if "tenant_id" in row]
    return {part.tenant_id for part in parts} | (set(scopes) - {SHARED})


def check_tenant(tenant: TenantID, reply: Any) -> None:
    """Refuses a reply that holds another clinic's data, so it is never shown under this clinic's name."""
    if clinics_in(reply) != {tenant}:
        raise ApiError("The reply held data of another clinic, so it is not shown.")


def without_images(text: str) -> str:
    """The text with every "![" escaped. Each markdown image starts with "![", inline or reference-style, so
    none is drawn: the browser would load the image's URL, and the URL could carry data out of the page. The
    text still reads the same. Every text the gateway sends goes through here before Streamlit renders it as
    markdown, labels and alerts included."""
    return text.replace("![", "!\\[")


# Clinical Q&A


def render_qa_panel(tenant: TenantID, mode: Mode) -> None:
    patient_id = st.text_input(
        "Patient id (optional)", key=f"patient_id_{tenant}", placeholder=f"{TENANT_PREFIX[tenant]}-0001"
    )
    question = st.text_area(
        "Question",
        key="question",
        max_chars=QUESTION_MAX_CHARS,
        placeholder="Which HbA1c level calls for a medication review?",
    )
    if st.button("Ask", key="ask", type="primary"):
        ask(tenant, mode, question, patient_id.strip() or None)
    elif (record := saved("qa", tenant)) is not None:
        render_qa_record(tenant, record)


def ask(tenant: TenantID, mode: Mode, question: str, patient_id: str | None) -> None:
    """Sends the question for the selected clinic and mode, adding each pipeline step to the status bar as it
    arrives, then shows the answer."""
    if not question.strip():
        st.warning("Type a question first.")
        return
    status = st.status("Running the pipeline…", expanded=True)
    events: list[PipelineStepEvent] = []
    response: ClinicalQueryResponse | None = None
    try:
        for item in build_client(tenant, mode).query(question.strip(), patient_id=patient_id):
            check_tenant(tenant, item)
            if isinstance(item, PipelineStepEvent):
                events.append(item)
                status.markdown(step_badge(item))
            else:
                response = item
        if response is None:
            raise ApiError("No answer came back from the gateway.")
    except ApiError as error:
        status.update(label="The question was not answered", state="error")
        st.error(without_images(error.detail))
        return
    status.update(label=f"Pipeline finished in {total_ms(events):.0f} ms", state="complete", expanded=True)
    record = {"question": question.strip(), "events": events, "response": response}
    save("qa", tenant, record)
    render_answer(record)


def step_badge(event: PipelineStepEvent) -> str:
    """One status-bar line: the step, its status and latency, and the gateway's friendly detail if any."""
    badge = f"`{event.step}` {STATUS_ICONS[event.status]} {event.status} · {event.latency_ms:.0f} ms"
    return f"{badge} · {without_images(event.detail)}" if event.detail else badge


def total_ms(events: list[PipelineStepEvent]) -> float:
    return sum(event.latency_ms for event in events)


def render_qa_record(tenant: TenantID, record: dict[str, Any]) -> None:
    """This clinic's last answer, shown again when the page reruns."""
    st.caption(f"Last question for {TENANT_NAMES[tenant]}: {record['question']}")
    with st.expander(f"Pipeline steps ({total_ms(record['events']):.0f} ms)"):
        for event in record["events"]:
            st.markdown(step_badge(event))
    render_answer(record)


def render_answer(record: dict[str, Any]) -> None:
    response: ClinicalQueryResponse = record["response"]
    st.subheader("Answer")
    st.markdown(without_images(response.answer))
    trace = without_images(response.trace_id)
    st.caption(f"Trace `{trace}` · {total_ms(record['events']):.0f} ms in the pipeline")
    if response.prognosis is not None:
        render_risk_card(response.prognosis)
    if response.citations:
        st.subheader("Sources")
        for passage in response.citations:
            with st.expander(without_images(f"{passage.doc_id} · {passage.source}")):
                st.caption(f"Scope: {passage.tenant_id} · relevance {passage.score:.2f}")
                st.caption(without_images(passage.text))
    if response.triples_used:
        render_triples(response.triples_used)
    if response.sql is not None:
        render_sql_result(response.sql)


def render_risk_card(prognosis: RDLPrognosis) -> None:
    """The readmission model's prediction for the patient the question is about."""
    with st.container(border=True):
        st.subheader(f"30-day readmission risk · {without_images(prognosis.patient_id)}")
        risk_column, level_column = st.columns(2)
        risk_column.metric("Predicted risk", f"{prognosis.readmission_risk:.0%}")
        level_column.metric("Risk level", prognosis.label)
        st.progress(prognosis.readmission_risk)
        st.caption(f"Model: {without_images(prognosis.model)}")


def render_triples(triples: list[Triple]) -> None:
    with st.expander(f"Knowledge-graph facts given to the model ({len(triples)})"):
        st.dataframe([triple.model_dump() for triple in triples], hide_index=True)


# Lab report


def render_lab_panel(tenant: TenantID, mode: Mode) -> None:
    upload = st.file_uploader(
        "Lab report image (PNG or JPEG, at most 5 MB)", type=["png", "jpg", "jpeg"], key=f"lab_file_{tenant}"
    )
    method = st.radio(
        "Read it with",
        list(LAB_METHODS),
        key="lab_method",
        horizontal=True,
        format_func=LAB_METHODS.__getitem__,
    )
    if st.button("Read report", key="lab_read", disabled=upload is None):
        read_lab_report(tenant, mode, upload, method)
    elif (result := saved("lab", tenant)) is not None:
        render_lab_result(result)


def read_lab_report(tenant: TenantID, mode: Mode, upload: Any, method: str) -> None:
    if upload.size > MAX_UPLOAD_BYTES:
        st.error("The image is larger than 5 MB. Upload a smaller scan.")
        return
    try:
        with st.spinner("Reading the report…"):
            result = build_client(tenant, mode).lab_report(upload.getvalue(), upload.name, method)
        check_tenant(tenant, result)
    except ApiError as error:
        st.error(without_images(error.detail))
        return
    save("lab", tenant, result)
    render_lab_result(result)


def render_lab_result(result: LabExtractionResult) -> None:
    patient_column, date_column, time_column = st.columns(3)
    patient_column.metric("Patient", without_images(result.patient_ref or "not found"))
    date_column.metric("Report date", result.report_date.isoformat() if result.report_date else "not found")
    time_column.metric("Read in", f"{result.latency_ms:.0f} ms")
    st.caption(f"Read with: {LAB_METHODS[result.method]}")
    if not result.biomarkers:
        st.info("None of the five biomarkers the app knows was found in this image.")
        return
    rows = [
        {"Biomarker": item.name, "Value": item.value, "Unit": item.unit, "Flag": FLAG_LABELS[item.flag]}
        for item in result.biomarkers
    ]
    st.dataframe(rows, hide_index=True)


# SQL explorer


def render_sql_panel(tenant: TenantID, mode: Mode) -> None:
    st.caption("Ask about this clinic's records. The query is read-only and returns only this clinic's rows.")
    question = st.text_input(
        "Data question", key="sql_question", placeholder="How many admissions per month in 2026?"
    )
    if st.button("Run", key="sql_run"):
        run_sql_question(tenant, mode, question)
    elif (result := saved("sql", tenant)) is not None:
        render_sql_result(result)


def run_sql_question(tenant: TenantID, mode: Mode, question: str) -> None:
    if not question.strip():
        st.warning("Type a question first.")
        return
    try:
        with st.spinner("Writing and running the query…"):
            result = build_client(tenant, mode).sql(question.strip())
        check_tenant(tenant, result)
    except ApiError as error:
        st.error(without_images(error.detail))
        return
    save("sql", tenant, result)
    render_sql_result(result)


def render_sql_result(result: SQLChartResponse) -> None:
    """The statement that ran, its chart (bar, line or pie) and its rows (a table when there is no chart)."""
    st.code(result.sql_executed, language="sql", wrap_lines=True)
    frame = chart_frame(result)
    if frame is not None and result.chart_type == "bar":
        st.bar_chart(frame, sort=False)
    elif frame is not None and result.chart_type == "line":
        st.line_chart(frame)
    elif frame is not None and result.chart_type == "pie":
        st.vega_lite_chart(pd.DataFrame({"label": frame.index, "value": frame.iloc[:, 0]}), PIE_SPEC)
    if not result.rows:
        st.info("The query returned no rows.")
    elif frame is None or result.chart_type == "table":
        st.dataframe(result.rows, hide_index=True)
    else:
        with st.expander(f"Rows ({len(result.rows)})"):
            st.dataframe(result.rows, hide_index=True)


def chart_frame(result: SQLChartResponse) -> pd.DataFrame | None:
    """The chart's data, one column per dataset, indexed by label; None when there is nothing to chart."""
    if result.chart_type == "table" or not result.labels or not result.datasets:
        return None
    if any(len(dataset.data) != len(result.labels) for dataset in result.datasets):
        return None
    columns = {dataset.label: dataset.data for dataset in result.datasets}
    return pd.DataFrame(columns, index=pd.Index(result.labels, name="label"))


main()
