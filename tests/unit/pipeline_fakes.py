"""Stand-ins for the parts a question passes through; none of them needs a server, a file or a network."""

from dataclasses import replace
from threading import Event

from model_server import HANG_S

from src.core.pii import Redactor
from src.core.schemas import (
    ClinicalQueryResponse,
    Passage,
    PipelineStepEvent,
    RDLPrognosis,
    RetrievalResult,
    SQLChartResponse,
    SQLResult,
    Triple,
)
from src.core.testing import FakeLLM, make_ctx
from src.pipeline.supervisor import Deps, run_query

CTX = make_ctx("Clinic_A")
PATIENT = "A-0001"
EVERY = ["TENANT_VERIFIED", "RDL_RISK", "ATLASKV", "RAG", "SAFE_SQL", "PII_GUARDRAIL", "ANSWER"]
QUESTION = "Why is the readmission risk high?"
ANALYTIC = "How many admissions per month in 2026?"
NAMES = ("Ayşe Yılmaz",)
ROWS = [{"month": "2026-01", "n": 3}]
TRIPLE = Triple(
    subject="Metformin", predicate="treats", object="diabetes", tenant_scope="SHARED", source="hetionet-v1.0"
)


def passage(text="Sepsis needs antibiotics.", tenant="SHARED", doc_id="PMQA-1", source="pubmedqa"):
    return Passage(doc_id=doc_id, tenant_id=tenant, text=text, score=0.5, source=source)


def prognosis(ctx, patient_id):
    return RDLPrognosis(
        tenant_id=ctx.tenant_id, patient_id=patient_id, readmission_risk=0.731, label="High", model="rdl"
    )


class Part:
    """One stand-in for every part: records the calls of any method in `calls`, then returns or raises."""

    def __init__(self, answer):
        self.calls = []
        self._answer = answer

    def __call__(self, *args):
        self.calls.append(args)
        if isinstance(self._answer, Exception):
            raise self._answer
        return self._answer(*args) if callable(self._answer) else self._answer

    predict = for_question = search = for_tenant = redact = __call__


class Gate:
    """A call that stops in `wait` until `open`; `entered` is set once it is there. `expired` says that nobody
    opened it: what was to happen while the call waited did not."""

    def __init__(self):
        self.entered, self._opened = Event(), Event()
        self.expired = False

    def wait(self, *_, **__):
        self.entered.set()
        self.expired = not self._opened.wait(HANG_S)

    def open(self):
        self._opened.set()


def fake_rag(*passages):
    return Part(lambda ctx, query: RetrievalResult(query=query, tenant_id=ctx.tenant_id, passages=passages))


def fake_run_sql(rows=ROWS):
    return Part(lambda ctx, sql: SQLResult(sql_executed=sql, rows=rows))


def fake_deps(llm=None, **parts):
    """Deps whose every part works; a keyword replaces one part."""
    deps = Deps(
        llm=llm or FakeLLM(["The answer."]),
        run_sql=fake_run_sql(),
        rag=fake_rag(passage()),
        predictor=Part(lambda ctx, patient_id, rows: prognosis(ctx, patient_id)),
        rows=Part(lambda ctx, table: []),
        knowledge=Part(([TRIPLE], "Facts:\n- Metformin treats diabetes")),
        redactor=Redactor(lambda ctx: NAMES),
    )
    return replace(deps, **parts)


def install_parts(app, **parts):
    """Gives the app parts that work but keeps its own model client and redactor."""
    own = app.state.deps
    app.state.deps = replace(fake_deps(), llm=own.llm, redactor=own.redactor)
    app.state.deps = replace(app.state.deps, **parts)
    return app


def answer_sql_question(ctx, question, llm, run_sql):
    """What the card of the SQL part says it does: one model call, one statement, a chart of the rows."""
    result = run_sql(ctx, llm.chat(ctx, [{"role": "user", "content": question}]))
    return SQLChartResponse(
        tenant_id=ctx.tenant_id,
        question=question,
        sql_executed=result.sql_executed,
        chart_type="table",
        labels=[],
        datasets=[],
        rows=result.rows,
    )


def install_sql_part(monkeypatch, part=answer_sql_question):
    monkeypatch.setattr("src.sql.tenant_sql_charts.answer_sql_question", part)


def ran(question=QUESTION, patient_id=None, deps=None, ctx=CTX):
    """The events and the result of a run; every item but the last is an event."""
    *events, result = run_query(ctx, question, patient_id, deps or fake_deps())
    assert isinstance(result, ClinicalQueryResponse)
    assert all(isinstance(event, PipelineStepEvent) for event in events)
    return events, result


def ends(events):
    """How each step ended: (status, detail) by step."""
    return {event.step: (event.status, event.detail) for event in events if event.status != "started"}
