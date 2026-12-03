"""The supervisor: one clinician's question through every step of the pipeline, as a LangGraph graph.

Each step tells that it started and how it ended. A step that fails ends in one fixed line and the run goes
on; the last thing a run gives is always its one result.
"""

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from functools import partial
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import langsmith
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from src.core.constants import SCHEMA_COLUMNS, SHARED
from src.core.errors import CrossTenantAccessError, LLMUnavailableError, UnsafeSQLError
from src.core.pii import Redactor
from src.core.ports import LLMClient, RunSQL
from src.core.schemas import (
    ClinicalQueryResponse,
    Passage,
    PipelineStepEvent,
    RDLPrognosis,
    SQLChartResponse,
    StepName,
    TenantContext,
    Triple,
)
from src.core.tenancy import check_patient_ids
from src.pipeline.guardrail import released
from src.pipeline.prompt import answer_messages, is_analytic

if TYPE_CHECKING:
    from src.atlaskv.context import KnowledgeContext
    from src.rag.tenant_rag import TenantRAG
    from src.rdl.predict import Predictor

log = logging.getLogger(__name__)

# A trace would send questions, prompts and rows out of the service, whatever the environment asks for.
langsmith.configure(enabled=False)

UNANSWERED = "The question could not be answered. Please try again."
REFUSAL = "This answer cannot be shown: it held information that must not leave the service."

_NOT_READY = "This part of the assistant is not ready yet."
_FAILED = "This step failed."
_OTHER_CLINIC = "Data of another clinic was refused."
_NO_ADMISSION = "No admission of this patient is known."
_WITHHELD = "The answer was withheld by the output guardrail."
_UNCHECKED = "The answer could not be checked for personal data."


@dataclass(frozen=True)
class Deps:
    """The parts a run uses; a part that is None is not ready."""

    llm: LLMClient | None
    run_sql: RunSQL | None
    rag: "TenantRAG | None"
    predictor: "Predictor | None"
    rows: Callable[[TenantContext, str], list[dict[str, Any]]] | None
    knowledge: "KnowledgeContext | None"
    redactor: Redactor | None


class _State(TypedDict, total=False):
    ctx: TenantContext
    question: str
    patient_id: str | None
    verified: bool
    prognosis: RDLPrognosis
    triples: list[Triple]
    knowledge: str
    passages: list[Passage]
    sql: SQLChartResponse
    redact: Callable[[str], str]
    answer: str


@dataclass(frozen=True)
class _Outcome:
    """What a step adds to the state, and how it ended."""

    update: Mapping[str, Any] = field(default_factory=dict)
    status: Literal["done", "blocked", "error"] = "done"
    detail: str = ""


_FAILURES: tuple[tuple[type[Exception] | tuple[type[Exception], ...], _Outcome], ...] = (
    (UnsafeSQLError, _Outcome(status="blocked", detail="The generated query was refused.")),
    (CrossTenantAccessError, _Outcome(status="blocked", detail=_OTHER_CLINIC)),
    (LLMUnavailableError, _Outcome(status="error", detail="The language model is unavailable.")),
    ((NotImplementedError, ImportError), _Outcome(status="error", detail=_NOT_READY)),
    (Exception, _Outcome(status="error", detail=_FAILED)),
)


def run_query(
    ctx: TenantContext, question: str, patient_id: str | None, deps: Deps
) -> Iterator[PipelineStepEvent | ClinicalQueryResponse]:
    """Each step's events as they happen, then the one result."""
    state: _State = {"ctx": ctx, "question": question, "patient_id": patient_id}
    events: list[PipelineStepEvent] = []
    with closing(_GRAPH.stream(state, context=deps, stream_mode=["custom", "values"])) as stream:
        for kind, item in stream:
            if kind == "values":
                state = item
                continue
            events = [*events, item]
            yield item
    yield ClinicalQueryResponse(
        trace_id=ctx.trace_id,
        tenant_id=ctx.tenant_id,
        answer=state.get("answer", UNANSWERED),
        citations=state.get("passages", []),
        prognosis=state.get("prognosis"),
        triples_used=state.get("triples", []),
        sql=state.get("sql"),
        events=events,
    )


def _verify(state: _State, deps: Deps) -> _Outcome:
    check_patient_ids(state["ctx"], state["question"], state["patient_id"] or "")
    return _Outcome({"verified": True})


def _risk(state: _State, deps: Deps) -> _Outcome:
    ctx, predictor, read = state["ctx"], _ready(deps.predictor), _ready(deps.rows)
    rows = {table: read(ctx, table) for table in SCHEMA_COLUMNS}
    prognosis = predictor.predict(ctx, state["patient_id"], rows)
    if prognosis is None:
        return _Outcome(detail=_NO_ADMISSION)
    _check_scopes([prognosis.tenant_id], ctx.tenant_id)
    return _Outcome({"prognosis": prognosis})


def _knowledge(state: _State, deps: Deps) -> _Outcome:
    ctx = state["ctx"]
    triples, text = _ready(deps.knowledge).for_question(ctx, state["question"], state.get("prognosis"))
    _check_scopes([triple.tenant_scope for triple in triples], SHARED, ctx.tenant_id)
    return _Outcome({"triples": triples, "knowledge": text})


def _retrieve(state: _State, deps: Deps) -> _Outcome:
    ctx = state["ctx"]
    passages = _ready(deps.rag).search(ctx, state["question"]).passages
    _check_scopes([passage.tenant_id for passage in passages], SHARED, ctx.tenant_id)
    return _Outcome({"passages": passages})


def _query_database(state: _State, deps: Deps) -> _Outcome:
    from src.sql.tenant_sql_charts import answer_sql_question  # a part that cannot be imported is not ready

    ctx = state["ctx"]
    sql = answer_sql_question(ctx, state["question"], _ready(deps.llm), _ready(deps.run_sql))
    _check_scopes([sql.tenant_id], ctx.tenant_id)
    return _Outcome({"sql": sql})


def _prepare_redaction(state: _State, deps: Deps) -> _Outcome:
    """Reads the names for the output guardrail; without them no answer may leave the service."""
    return _Outcome({"redact": _ready(deps.redactor).for_tenant(state["ctx"])})


def _answer(state: _State, deps: Deps) -> _Outcome:
    if "redact" not in state:
        return _Outcome(status="blocked", detail=_UNCHECKED)
    messages = answer_messages(
        state["question"],
        prognosis=state.get("prognosis"),
        knowledge=state.get("knowledge", ""),
        sql=state.get("sql"),
        passages=state.get("passages", ()),
        redact=state["redact"] if state["ctx"].mode == "CLOUD_NIM" else str,
    )
    reply = _ready(deps.llm).chat(state["ctx"], messages)
    answer = released(state["ctx"], reply, state["redact"])
    if answer is None:
        return _Outcome({"answer": REFUSAL}, "blocked", _WITHHELD)
    return _Outcome({"answer": answer})


def _ready[T](part: T | None) -> T:
    if part is None:
        raise NotImplementedError
    return part


def _check_scopes(found: Sequence[str], *allowed: str) -> None:
    """A part that returns anything of another clinic is not trusted with the rest."""
    if not set(found) <= set(allowed):
        raise CrossTenantAccessError(_OTHER_CLINIC)


Step = Callable[[_State, Deps], _Outcome]


def _node(step: StepName, work: Step) -> Callable[[_State, Runtime[Deps]], dict[str, Any]]:
    """The graph's node of a step: it says that the step started, does the work and says how it ended."""

    def node(state: _State, runtime: Runtime[Deps]) -> dict[str, Any]:
        ctx = state["ctx"]
        event = partial(
            PipelineStepEvent, trace_id=ctx.trace_id, tenant_id=ctx.tenant_id, step=step, mode=ctx.mode
        )
        runtime.stream_writer(event(status="started"))
        begun = perf_counter()
        outcome = _attempt(step, work, state, runtime.context)
        latency_ms = (perf_counter() - begun) * 1000
        runtime.stream_writer(event(status=outcome.status, detail=outcome.detail, latency_ms=latency_ms))
        return dict(outcome.update)

    return node


def _attempt(step: StepName, work: Step, state: _State, deps: Deps) -> _Outcome:
    """The step's outcome; an error is logged by its kind only: its text can hold data."""
    try:
        return work(state, deps)
    except Exception as error:
        log.warning("step %s failed: %s", step, type(error).__name__)
        return next(outcome for kind, outcome in _FAILURES if isinstance(error, kind))


def _after_verification(state: _State) -> str:
    if "verified" not in state:
        return END
    return "ATLASKV" if state["patient_id"] is None else "RDL_RISK"


def _after_retrieval(state: _State) -> str:
    return "SAFE_SQL" if is_analytic(state["question"]) else "PII_GUARDRAIL"


_STEPS: dict[StepName, Step] = {
    "TENANT_VERIFIED": _verify,
    "RDL_RISK": _risk,
    "ATLASKV": _knowledge,
    "RAG": _retrieve,
    "SAFE_SQL": _query_database,
    "PII_GUARDRAIL": _prepare_redaction,
    "ANSWER": _answer,
}


def _graph() -> Any:
    graph = StateGraph(_State, context_schema=Deps)
    for step, work in _STEPS.items():
        graph.add_node(step, _node(step, work))
    graph.add_edge(START, "TENANT_VERIFIED")
    graph.add_conditional_edges("TENANT_VERIFIED", _after_verification, ["RDL_RISK", "ATLASKV", END])
    graph.add_edge("RDL_RISK", "ATLASKV")
    graph.add_edge("ATLASKV", "RAG")
    graph.add_conditional_edges("RAG", _after_retrieval, ["SAFE_SQL", "PII_GUARDRAIL"])
    graph.add_edge("SAFE_SQL", "PII_GUARDRAIL")
    graph.add_edge("PII_GUARDRAIL", "ANSWER")
    graph.add_edge("ANSWER", END)
    return graph.compile()


_GRAPH = _graph()
