"""The Lab report and Clinic insights tabs of the UI."""

import pytest

from src.core.schemas import Biomarker, ChartDataset
from tests.unit.ui_fakes import DETAIL, LOCK_ICON, PNG_BYTES, calls, run, select, shown_text, start_app
from ui.api_client import ApiError
from ui.common import EMPTY_QUESTION_LINE, MAX_UPLOAD_BYTES, OTHER_CLINIC_LINE

BIOMARKERS = [
    Biomarker(name="HbA1c", value=7.2, unit="%", flag="HIGH"),
    Biomarker(name="Hemoglobin", value=10.1, unit="g/dL", flag="LOW"),
    Biomarker(name="Glucose", value=90.0, unit="mg/dL", flag="NORMAL"),
]


def _read_report(app, tenant="Clinic_A", name="report.png", data=PNG_BYTES):
    # As in a browser: the upload reruns the page and enables "Read report", then the click reads it.
    app.file_uploader(key=f"lab_file_{tenant}").set_value((name, data, "image/png"))
    run(app)
    app.button(key="lab_read").click()
    return run(app)


def _result_table(app):
    frames = [getattr(table.value, "data", table.value) for table in app.dataframe]
    (table,) = [frame for frame in frames if "Flag" in frame.columns]
    return table


# ---- Lab report --------------------------------------------------------------------------------------------


def test_lab_report_is_read_with_ocr_by_default():
    log = []
    app = start_app(log)
    mode = app.radio(key="mode").value
    _read_report(app)
    assert calls(log, "lab_report") == [("lab_report", "Clinic_A", mode, "report.png", "OCR_LLM")]


def test_lab_report_uses_the_chosen_method():
    log = []
    app = start_app(log)
    app.radio(key="lab_method").set_value("VLM_NIM")
    _read_report(app)
    assert [call[4] for call in calls(log, "lab_report")] == ["VLM_NIM"]


def test_lab_table_flags_and_reference_ranges():
    app = start_app([], lab_fields={"biomarkers": BIOMARKERS, "patient_ref": "A-0002"})

    _read_report(app)

    table = _result_table(app)
    assert list(table["Flag"]) == ["▲ HIGH", "▼ LOW", "Normal"]
    assert table["Reference range"].iloc[0] == "4–5.6"
    assert "2 of 3 results outside the reference range" in shown_text(app)


def test_oversized_upload_is_refused_without_a_call():
    log = []
    app = start_app(log)

    _read_report(app, data=PNG_BYTES + bytes(MAX_UPLOAD_BYTES))

    assert calls(log, "lab_report") == []
    assert any("5 MB" in error.value for error in app.error)


def test_lab_result_stays_with_its_clinic():
    app = start_app([], lab_fields={"biomarkers": BIOMARKERS, "patient_ref": "A-0002"})
    _read_report(app)
    assert "A-0002" in shown_text(app)

    app = select(app, "Clinic_B")

    assert "A-0002" not in shown_text(app)


def test_lab_report_of_another_clinics_patient_shows_a_lock_warning():
    app = start_app([], lab_error=ApiError(DETAIL, 403))
    _read_report(app)
    assert [warning for warning in app.warning if warning.icon == LOCK_ICON]


def test_lab_result_of_the_other_clinic_is_refused():
    app = start_app([], lab_fields={"tenant_id": "Clinic_B", "biomarkers": BIOMARKERS})

    _read_report(app)

    assert [error.value for error in app.error] == [OTHER_CLINIC_LINE]
    assert len(app.dataframe) == 0


# ---- Clinic insights ---------------------------------------------------------------------------------------

BAR_FIELDS = {
    "chart_type": "bar",
    "labels": ["Jan", "Feb"],
    "datasets": [ChartDataset(label="admissions", data=[14.0, 9.0])],
    "rows": [{"month": "Jan", "admissions": 14}, {"month": "Feb", "admissions": 9}],
    "sql_executed": "SELECT month, admissions FROM monthly LIMIT 100",
}


def _run_sql(app, question):
    app.text_input(key="sql_question").set_value(question)
    app.button(key="sql_run").click()
    return run(app)


def test_example_chip_fills_the_field_and_sends_its_label():
    log = []
    app = start_app(log)
    label = app.button(key="insight_0").label

    app.button(key="insight_0").click()
    run(app)

    assert [call[3] for call in calls(log, "sql")] == [label]
    assert app.text_input(key="sql_question").value == label


def test_sql_question_is_trimmed():
    log = []
    _run_sql(start_app(log), "  How many admissions?  ")
    assert [call[3] for call in calls(log, "sql")] == ["How many admissions?"]


def test_whitespace_sql_question_sends_nothing_and_warns():
    log = []
    app = _run_sql(start_app(log), "   ")
    assert calls(log, "sql") == []
    assert any(EMPTY_QUESTION_LINE in warning.value for warning in app.warning)


def test_bar_answer_draws_a_chart_and_keeps_the_sql_in_an_expander():
    app = start_app([], sql_fields=BAR_FIELDS)

    _run_sql(app, "Admissions per month?")

    assert app.get("arrow_vega_lite_chart") or app.get("vega_lite_chart")
    sql = BAR_FIELDS["sql_executed"]
    in_expanders = [code for expander in app.expander for code in expander.code if sql in code.value]
    everywhere = [code for code in app.code if sql in code.value]
    assert in_expanders and len(everywhere) == len(in_expanders)


@pytest.mark.parametrize(
    ("chart_type", "labels", "names"),
    [
        ("bar", ["Jan", "Feb"], ("value", "label")),
        ("bar", ["Jan", "Feb"], ("series",)),
        ("line", ["2026-01-01", "2026-01-02"], ("label",)),
        ("line", ["2026-01-01", "2026-01-02"], ("index",)),
    ],
    ids=["bar-value-and-label", "bar-series", "line-label", "line-index"],
)
def test_datasets_named_like_chart_fields_still_draw(chart_type, labels, names):
    datasets = [ChartDataset(label=name, data=[14.0, 9.0]) for name in names]
    fields = BAR_FIELDS | {"chart_type": chart_type, "labels": labels, "datasets": datasets}
    app = start_app([], sql_fields=fields)

    _run_sql(app, "Admissions per month?")

    assert not app.exception
    assert app.get("arrow_vega_lite_chart") or app.get("vega_lite_chart")


def test_answer_without_rows_says_so():
    app = _run_sql(start_app([]), "Admissions per month?")
    assert any("no rows" in info.value for info in app.info)


@pytest.mark.parametrize(
    ("options", "line"),
    [
        ({"sql_error": ApiError(DETAIL)}, DETAIL),
        ({"sql_fields": {"tenant_id": "Clinic_B"}}, OTHER_CLINIC_LINE),
    ],
    ids=["gateway-error", "other-clinic"],
)
def test_failed_sql_shows_one_error(options, line):
    app = _run_sql(start_app([], **options), "Admissions per month?")
    assert [error.value for error in app.error] == [line]
