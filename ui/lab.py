"""The lab report panel: upload a scan or photo, read it with text recognition or a vision model, and show
each result next to its reference range with the values outside it flagged."""

from typing import Any

import pandas as pd
import streamlit as st

from src.core.constants import REF_RANGES
from src.core.schemas import LabExtractionResult, Mode, TenantID
from ui.api_client import ApiError
from ui.common import (
    MAX_UPLOAD_BYTES,
    build_client,
    duration,
    fetch,
    save,
    saved,
    show_problem,
    without_images,
)

INTRO_LINE = (
    "Upload a photo or scan of a lab report. AegisMed reads Hemoglobin, WBC, Glucose, Creatinine and HbA1c "
    "and flags values outside the reference range."
)
# OCR first, so the default keeps the image on this machine: images are not redacted before a cloud call.
LAB_METHODS = {
    "OCR_LLM": "Text recognition on this server (the image stays here)",
    "VLM_NIM": "Cloud vision model (the image is sent to NVIDIA)",
}
FLAG_LABELS = {"HIGH": "▲ HIGH", "LOW": "▼ LOW", "NORMAL": "Normal"}
NOT_FOUND = "Not found"
HIGH_FLAG_STYLE = "background-color: #FDECEA; color: #A51D12; font-weight: 600"
LOW_FLAG_STYLE = "background-color: #E6EEF9; color: #1D4E89; font-weight: 600"
FLAG_STYLES = {FLAG_LABELS["HIGH"]: HIGH_FLAG_STYLE, FLAG_LABELS["LOW"]: LOW_FLAG_STYLE}
FLAG_COLUMN = "Flag"


def render_lab_panel(tenant: TenantID, mode: Mode) -> None:
    st.caption(INTRO_LINE)
    upload = st.file_uploader(
        "Lab report image",
        type=["png", "jpg", "jpeg"],
        key=f"lab_file_{tenant}",
        help="PNG or JPEG, up to 5 MB.",
    )
    method = st.radio(
        "Read it with",
        list(LAB_METHODS),
        key="lab_method",
        horizontal=True,
        format_func=LAB_METHODS.__getitem__,
    )
    clicked = st.button(
        "Read report",
        key="lab_read",
        type="primary",
        icon=":material/document_scanner:",
        disabled=upload is None,
    )
    if clicked:
        read_lab_report(tenant, mode, upload, method)
    elif (result := saved("lab", tenant)) is not None:
        render_lab_result(result)


def read_lab_report(tenant: TenantID, mode: Mode, upload: Any, method: str) -> None:
    if upload.size > MAX_UPLOAD_BYTES:
        st.error("This image is larger than 5 MB. Upload a smaller scan or photo.", icon=":material/error:")
        return
    try:
        with st.spinner("Reading the report…"):
            result = fetch(
                tenant, lambda: build_client(tenant, mode).lab_report(upload.getvalue(), upload.name, method)
            )
    except ApiError as error:
        show_problem(tenant, error)
        return
    save("lab", tenant, result)
    render_lab_result(result)


def render_lab_result(result: LabExtractionResult) -> None:
    patient_column, date_column, time_column = st.columns(3)
    patient_column.metric("Patient", without_images(result.patient_ref) if result.patient_ref else NOT_FOUND)
    date_column.metric("Report date", result.report_date.isoformat() if result.report_date else NOT_FOUND)
    time_column.metric("Read in", duration(result.latency_ms))
    st.caption(f"Read with: {LAB_METHODS[result.method]}")
    if not result.biomarkers:
        st.info(
            "None of the five tests AegisMed reads was found in this image. "
            "Try a sharper photo or the other reading method."
        )
        return
    outside = sum(item.flag != "NORMAL" for item in result.biomarkers)
    total = len(result.biomarkers)
    if outside:
        st.markdown(f"**{outside} of {total} results outside the reference range**")
    else:
        st.markdown(f"**All {total} results are inside the reference range**")
    styled = lab_table(result).style.map(flag_style, subset=[FLAG_COLUMN]).format({"Result": "{:g}"})
    st.table(styled, hide_index=True)  # a static table: five rows, every value readable at once


def lab_table(result: LabExtractionResult) -> pd.DataFrame:
    """One row per biomarker in the report's order, with its reference range and flag."""
    rows = [
        {
            "Test": item.name,
            "Result": item.value,
            "Unit": item.unit,
            "Reference range": "{:g}–{:g}".format(*REF_RANGES[item.name]),
            FLAG_COLUMN: FLAG_LABELS[item.flag],
        }
        for item in result.biomarkers
    ]
    return pd.DataFrame(rows)


def flag_style(label: str) -> str:
    return FLAG_STYLES.get(label, "")
