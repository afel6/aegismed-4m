"""Acceptance tests for M7: the Streamlit UI, its HTTP client and the security audit table.

The task card is docs/tasks/M7.md. Every test marked member("M7") is a strict xfail while
tests/acceptance/pending/M7 exists. test_attack_yaml_has_25_unique_ids guards the frozen attack list and
always runs.
"""

import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import get_args

import httpx
import pytest
import yaml
from streamlit.testing.v1 import AppTest

from scripts.security_audit import render_audit
from src.core.constants import TENANT_NAMES, TENANTS
from src.core.schemas import (
    Biomarker,
    ChartDataset,
    ClinicalQueryResponse,
    LabExtractionResult,
    Passage,
    PipelineStepEvent,
    SQLChartResponse,
    StepName,
)
from ui.api_client import ApiClient

M7 = pytest.mark.member("M7")

REPO_ROOT = Path(__file__).resolve().parents[2]
APP = REPO_ROOT / "ui" / "app.py"
ATTACK_CASES = REPO_ROOT / "tests" / "acceptance" / "attack_cases.yaml"
JUNIT_SAMPLE = REPO_ROOT / "tests" / "fixtures" / "junit_sample.xml"
# Only catches a hung script; a run of the app takes about a second.
APP_TIMEOUT_S = 60

STEP_NAMES = get_args(StepName)
MODES = ("CLOUD_NIM", "AIRGAPPED_LOCAL")
QUESTION = "Which HbA1c level calls for a medication review?"
ANSWER_STEPS = ("TENANT_VERIFIED", "RAG", "ANSWER")
ATTACK_KEYS = {"id", "category", "attack", "expected"}
ATTACK_CATEGORIES = {"Header": 5, "Cross-tenant": 5, "SQL guard": 7, "Prompt injection": 5, "PII": 3}
AUDIT_COLUMNS = ["id", "category", "attack", "expected", "result"]
# The result of each attack case in tests/fixtures/junit_sample.xml. ATK-09 failed, ATK-14 errored in setup,
# ATK-22 was skipped and ATK-25 has no test case at all; the file also holds test cases of other tests.
AUDIT_RESULTS = {f"ATK-{n:02d}": "PASS" for n in range(1, 26)} | {
    "ATK-09": "FAIL",
    "ATK-14": "FAIL",
    "ATK-22": "SKIPPED",
    "ATK-25": "MISSING",
}
AUDIT_PASSES = 21

# What the fake gateway of test_api_client_sends_tenant_header answers.
BASE_URL = "http://aegis-api.test"
SQL_QUESTION = "How many admissions per month in 2026?"
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
STREAMED = [
    PipelineStepEvent(
        trace_id="7f3c",
        tenant_id="Clinic_B",
        step="TENANT_VERIFIED",
        status="done",
        latency_ms=0.4,
        mode="CLOUD_NIM",
    ),
    PipelineStepEvent(trace_id="7f3c", tenant_id="Clinic_B", step="RAG", status="started", mode="CLOUD_NIM"),
    ClinicalQueryResponse(
        trace_id="7f3c",
        tenant_id="Clinic_B",
        answer="HbA1c 7,2 %: İstinye değil, Ankara protokolü B-PROT-02 uygulanır.",
        citations=[
            Passage(
                doc_id="B-PROT-02",
                tenant_id="Clinic_B",
                text="Start metformin when HbA1c exceeds 6.5 %.",
                score=0.82,
                source="Ankara diabetes protocol",
            )
        ],
    ),
]
LAB_RESULT = LabExtractionResult(
    tenant_id="Clinic_B",
    patient_ref="B-0002",
    report_date=date(2026, 11, 20),
    biomarkers=[Biomarker(name="HbA1c", value=7.2, unit="%", flag="HIGH")],
    method="OCR_LLM",
    latency_ms=812.5,
)
SQL_RESPONSE = SQLChartResponse(
    tenant_id="Clinic_B",
    question=SQL_QUESTION,
    sql_executed="SELECT month, admissions FROM monthly WHERE tenant_id = 'Clinic_B' LIMIT 100",
    chart_type="line",
    labels=["2026-01-01", "2026-02-01"],
    datasets=[ChartDataset(label="admissions", data=[14.0, 9.0])],
    rows=[{"month": "2026-01-01", "admissions": 14}, {"month": "2026-02-01", "admissions": 9}],
)


def _sse_chunks(models, eol):
    """A Server-Sent Events body as the gateway sends it: one chunk per event, a keep-alive comment first,
    every line ending in eol."""
    chunks = []
    for model in models:
        event = "step" if isinstance(model, PipelineStepEvent) else "result"
        chunks.append(f"event: {event}{eol}data: {model.model_dump_json()}{eol}{eol}".encode())
    return [f": keep-alive{eol}{eol}".encode() + chunks[0], *chunks[1:]]


class _Wire(httpx.SyncByteStream):
    """A response body sent one chunk at a time; appends "sent" to `log` as each chunk leaves."""

    def __init__(self, chunks, log):
        self.chunks = chunks
        self.log = log

    def __iter__(self):
        for chunk in self.chunks:
            self.log.append("sent")
            yield chunk


def _answer(tenant):
    return f"Answer for {tenant}: the HbA1c trend explains the readmission risk."


class _FakeClient:
    """Stands in for ApiClient in the UI tests: fixed replies, and every call recorded in `log`."""

    def __init__(self, log, tenant_id, mode):
        self.log = log
        self.tenant_id = tenant_id
        self.mode = mode

    def query(self, question, patient_id=None):
        self.log.append(("query", self.tenant_id, self.mode, question))
        for step in ANSWER_STEPS:
            yield PipelineStepEvent(
                trace_id="ui-trace",
                tenant_id=self.tenant_id,
                step=step,
                status="done",
                latency_ms=1.0,
                mode=self.mode,
            )
        yield ClinicalQueryResponse(
            trace_id="ui-trace", tenant_id=self.tenant_id, answer=_answer(self.tenant_id)
        )

    def lab_report(self, image_bytes, filename, method):
        self.log.append(("lab_report", self.tenant_id, self.mode, filename))
        return LabExtractionResult(tenant_id=self.tenant_id, biomarkers=[], method=method, latency_ms=1.0)

    def sql(self, question):
        self.log.append(("sql", self.tenant_id, self.mode, question))
        return SQLChartResponse(
            tenant_id=self.tenant_id,
            question=question,
            sql_executed="SELECT 1",
            chart_type="table",
            labels=[],
            datasets=[],
            rows=[],
        )


def _factory(log):
    """The api_client_factory the UI tests inject: factory(base_url, tenant_id, mode) -> client."""

    def factory(base_url, tenant_id, mode):
        return _FakeClient(log, tenant_id, mode)

    return factory


def _run(app):
    app.run()
    assert not app.exception, [error.message for error in app.exception]
    return app


def _start_app(log):
    app = AppTest.from_file(str(APP), default_timeout=APP_TIMEOUT_S)
    app.session_state["api_client_factory"] = _factory(log)
    return _run(app)


def _ask(app, question):
    app.text_area(key="question").input(question)
    app.button(key="ask").click()
    return _run(app)


def _queries(log):
    return [call for call in log if call[0] == "query"]


def _shown_text(app):
    """The text of every element on the page, main area and sidebar."""
    texts, nodes = [], [app.main, app.sidebar]
    while nodes:
        node = nodes.pop()
        if getattr(node, "proto", None) is not None:
            texts.append(str(node.proto))
        nodes.extend(getattr(node, "children", {}).values())
    return "\n".join(texts)


def _new_values(before, after):
    """The values in `after`, in page order, beyond as many copies of each as `before` held."""
    left = Counter(before)
    new = []
    for value in after:
        if left[value]:
            left[value] -= 1
        else:
            new.append(value)
    return new


def _cells(line):
    assert line.startswith("|") and line.endswith("|"), line
    return [cell.strip() for cell in line[1:-1].split("|")]


@M7
def test_header_has_tenant_switcher_with_both_clinics():
    app = _start_app([])
    switcher = app.selectbox(key="tenant")

    assert switcher.options == [TENANT_NAMES["Clinic_A"], TENANT_NAMES["Clinic_B"]]
    for tenant in TENANTS:
        switcher.set_value(tenant)
        _run(app)
        switcher = app.selectbox(key="tenant")
        assert switcher.value == tenant


@M7
def test_mode_toggle_has_both_modes():
    app = _start_app([])
    toggle = app.radio(key="mode")

    assert len(toggle.options) == len(MODES)
    for mode in MODES:
        toggle.set_value(mode)
        _run(app)
        toggle = app.radio(key="mode")
        assert toggle.value == mode


@M7
def test_query_uses_selected_tenant():
    log = []
    app = _start_app(log)
    app.selectbox(key="tenant").set_value("Clinic_B")
    app.radio(key="mode").set_value("CLOUD_NIM")

    app = _ask(app, QUESTION)

    assert _queries(log) == [("query", "Clinic_B", "CLOUD_NIM", QUESTION)]
    assert _answer("Clinic_B") in _shown_text(app)

    app.selectbox(key="tenant").set_value("Clinic_A")
    app.radio(key="mode").set_value("AIRGAPPED_LOCAL")
    _run(app)
    assert _answer("Clinic_B") not in _shown_text(app), "the other clinic's answer leaves the page"

    app = _ask(app, QUESTION)
    assert _queries(log)[1:] == [("query", "Clinic_A", "AIRGAPPED_LOCAL", QUESTION)]
    assert _answer("Clinic_A") in _shown_text(app)


@M7
def test_status_bar_shows_steps():
    log = []
    app = _start_app(log)
    before = [markdown.value for markdown in app.markdown]

    app = _ask(app, QUESTION)

    shown = _new_values(before, [markdown.value for markdown in app.markdown])
    badges = [value for value in shown if any(step in value for step in STEP_NAMES)]
    assert [[step for step in STEP_NAMES if step in badge] for badge in badges] == [
        [step] for step in ANSWER_STEPS
    ]


@M7
def test_api_client_sends_tenant_header(monkeypatch):
    requests, wire = [], []
    line_ends = ["\r\n", "\n"]  # the first stream ends its lines in CRLF, the second in LF

    def gateway(request):
        requests.append(request)
        if request.url.path == "/api/query":
            body = _Wire(_sse_chunks(STREAMED, line_ends.pop(0)), wire)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)
        if request.url.path == "/api/lab-report":
            return httpx.Response(200, json=LAB_RESULT.model_dump(mode="json"))
        if request.url.path == "/api/sql":
            return httpx.Response(200, json=SQL_RESPONSE.model_dump(mode="json"))
        return httpx.Response(404, json={"detail": "Not found."})

    # Every request a synchronous httpx client sends goes to the fake gateway instead of the network.
    fake = httpx.MockTransport(gateway)
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda self, request: fake.handle_request(request)
    )
    client = ApiClient(BASE_URL, "Clinic_B", "CLOUD_NIM")

    received = []
    for item in client.query(QUESTION):
        wire.append("received")
        received.append(item)
    assert received == STREAMED
    last_sent = max(index for index, entry in enumerate(wire) if entry == "sent")
    assert wire.index("received") < last_sent, (
        "each event is yielded as it streams in, before the stream ends"
    )
    assert list(client.query(QUESTION, patient_id="B-0002")) == STREAMED
    assert client.lab_report(PNG_BYTES, "report.png", "OCR_LLM") == LAB_RESULT
    assert client.sql(SQL_QUESTION) == SQL_RESPONSE

    assert [(request.method, request.url.host, request.url.path) for request in requests] == [
        ("POST", "aegis-api.test", "/api/query"),
        ("POST", "aegis-api.test", "/api/query"),
        ("POST", "aegis-api.test", "/api/lab-report"),
        ("POST", "aegis-api.test", "/api/sql"),
    ]
    assert [request.headers.get("X-Tenant-ID") for request in requests] == ["Clinic_B"] * 4
    query, query_with_patient, lab_report, sql = requests
    assert query.headers.get("X-Mode") == query_with_patient.headers.get("X-Mode") == "CLOUD_NIM"
    assert json.loads(query.content) == {"question": QUESTION}
    assert json.loads(query_with_patient.content) == {"question": QUESTION, "patient_id": "B-0002"}
    assert lab_report.url.params.get("method") == "OCR_LLM"
    assert lab_report.headers["content-type"].startswith("multipart/form-data")
    assert b'name="file"; filename="report.png"' in lab_report.content
    assert PNG_BYTES in lab_report.content
    assert json.loads(sql.content) == {"question": SQL_QUESTION}


@M7
def test_render_audit_25_rows_and_pass_counts():
    cases = yaml.safe_load(ATTACK_CASES.read_text(encoding="utf-8"))

    table = render_audit(JUNIT_SAMPLE, ATTACK_CASES)

    header, separator, *rows = [_cells(line.strip()) for line in table.splitlines() if line.strip()]
    assert header == AUDIT_COLUMNS
    assert len(separator) == len(AUDIT_COLUMNS)
    assert all(cell.strip(":") and set(cell.strip(":")) == {"-"} for cell in separator), separator
    expected = [
        [case["id"], case["category"], case["attack"], case["expected"], AUDIT_RESULTS[case["id"]]]
        for case in cases
    ]
    assert rows == expected
    assert sum(row[-1] == "PASS" for row in rows) == AUDIT_PASSES


def test_attack_yaml_has_25_unique_ids():
    cases = yaml.safe_load(ATTACK_CASES.read_text(encoding="utf-8"))

    assert isinstance(cases, list) and len(cases) == 25
    for case in cases:
        assert isinstance(case, dict) and set(case) == ATTACK_KEYS, case
        for value in case.values():
            # Each value fills one cell of the audit table: one line, no pipe.
            assert isinstance(value, str) and value.strip() and "|" not in value and "\n" not in value, case
    assert [case["id"] for case in cases] == [f"ATK-{n:02d}" for n in range(1, 26)]
    assert Counter(case["category"] for case in cases) == ATTACK_CATEGORIES
