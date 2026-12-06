"""A configurable stand-in for the gateway client of the UI, and the helpers the UI tests share.

`start_app(log, **options)` runs the app with a fake client. `log` collects every call as a tuple:
("query", tenant, mode, question, patient_id), ("lab_report", tenant, mode, filename, method) and
("sql", tenant, mode, question).
"""

from dataclasses import dataclass, field
from typing import Any

from streamlit.testing.v1 import AppTest

from src.core.schemas import (
    ClinicalQueryResponse,
    LabExtractionResult,
    Passage,
    PipelineStepEvent,
    RDLPrognosis,
    SQLChartResponse,
)
from tests.acceptance.test_m7_ui_security import (
    ANSWER_STEPS,
    APP,
    APP_TIMEOUT_S,
    PNG_BYTES,  # noqa: F401
)
from tests.acceptance.test_m7_ui_security import _answer as default_answer
from tests.acceptance.test_m7_ui_security import _ask as ask  # noqa: F401
from tests.acceptance.test_m7_ui_security import _new_values as new_values  # noqa: F401
from tests.acceptance.test_m7_ui_security import _run as run
from tests.acceptance.test_m7_ui_security import _shown_text as shown_text  # noqa: F401

LOCK_ICON = ":material/lock:"
DETAIL = "The gateway line for this failure."
STEP_LATENCY_MS = 1.0
CITATION_SCORE = 0.8


@dataclass(frozen=True)
class Script:
    """What the fake client yields, returns or raises. Every field has the reply of a good request."""

    answer: str | None = None
    citations: tuple[tuple[str, str], ...] = ()  # (doc_id, source) of each cited passage
    citation_tenant: str | None = None
    prognosis: dict[str, Any] | None = None  # the fields of an RDLPrognosis; tenant_id defaults to the clinic
    steps: tuple[tuple[str, str, str], ...] = tuple((step, "done", "") for step in ANSWER_STEPS)
    error_before: Exception | None = None  # raised when the stream starts
    error_mid: Exception | None = None  # raised after the first step event
    reply_tenant: str | None = None  # the tenant_id of the final answer
    lab_fields: dict[str, Any] = field(default_factory=dict)
    lab_error: Exception | None = None
    sql_fields: dict[str, Any] = field(default_factory=dict)
    sql_error: Exception | None = None


class FakeClient:
    def __init__(self, log, script, tenant_id, mode):
        self.log = log
        self.script = script
        self.tenant_id = tenant_id
        self.mode = mode

    def _step(self, step, status, detail):
        return PipelineStepEvent(
            trace_id="ui-trace",
            tenant_id=self.tenant_id,
            step=step,
            status=status,
            latency_ms=STEP_LATENCY_MS,
            mode=self.mode,
            detail=detail,
        )

    def _response(self):
        script = self.script
        scope = script.citation_tenant or self.tenant_id
        citations = [
            Passage(doc_id=doc_id, tenant_id=scope, text="Cited text.", score=CITATION_SCORE, source=source)
            for doc_id, source in script.citations
        ]
        prognosis = None
        if script.prognosis is not None:
            prognosis = RDLPrognosis(**{"tenant_id": self.tenant_id, **script.prognosis})
        answer = script.answer if script.answer is not None else default_answer(self.tenant_id)
        return ClinicalQueryResponse(
            trace_id="ui-trace",
            tenant_id=script.reply_tenant or self.tenant_id,
            answer=answer,
            citations=citations,
            prognosis=prognosis,
        )

    def query(self, question, patient_id=None):
        self.log.append(("query", self.tenant_id, self.mode, question, patient_id))
        if self.script.error_before is not None:
            raise self.script.error_before
        for index, (step, status, detail) in enumerate(self.script.steps):
            yield self._step(step, status, detail)
            if index == 0 and self.script.error_mid is not None:
                raise self.script.error_mid
        yield self._response()

    def lab_report(self, image_bytes, filename, method):
        self.log.append(("lab_report", self.tenant_id, self.mode, filename, method))
        if self.script.lab_error is not None:
            raise self.script.lab_error
        fields = {
            "tenant_id": self.tenant_id,
            "biomarkers": [],
            "method": method,
            "latency_ms": STEP_LATENCY_MS,
        } | self.script.lab_fields
        return LabExtractionResult(**fields)

    def sql(self, question):
        self.log.append(("sql", self.tenant_id, self.mode, question))
        if self.script.sql_error is not None:
            raise self.script.sql_error
        fields = {
            "tenant_id": self.tenant_id,
            "question": question,
            "sql_executed": "SELECT 1",
            "chart_type": "table",
            "labels": [],
            "datasets": [],
            "rows": [],
        } | self.script.sql_fields
        return SQLChartResponse(**fields)


def factory(log, script):
    """The api_client_factory the app takes from the session state: factory(base_url, tenant_id, mode)."""

    def build(base_url, tenant_id, mode):
        return FakeClient(log, script, tenant_id, mode)

    return build


def start_app(log, **options):
    app = AppTest.from_file(str(APP), default_timeout=APP_TIMEOUT_S)
    app.session_state["api_client_factory"] = factory(log, Script(**options))
    return run(app)


def select(app, tenant):
    app.selectbox(key="tenant").set_value(tenant)
    return run(app)


def calls(log, kind):
    return [call for call in log if call[0] == kind]


def chips(app, prefix):
    return [button for button in app.button if (button.key or "").startswith(prefix)]


def markdown_values(app):
    return [markdown.value for markdown in app.markdown]
