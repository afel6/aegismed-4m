"""Parts that fail or leak: what a run does then."""

import logging
import sys

import langsmith.utils
import psycopg
import pytest
from pipeline_fakes import (
    ANALYTIC,
    EVERY,
    NAMES,
    PATIENT,
    QUESTION,
    TRIPLE,
    Part,
    answer_sql_question,
    ends,
    fake_deps,
    fake_rag,
    install_sql_part,
    passage,
    prognosis,
    ran,
)

from src.core.constants import SCHEMA_COLUMNS
from src.core.errors import CrossTenantAccessError, LLMUnavailableError, UnsafeSQLError
from src.core.pii import RedactingLLM, Redactor
from src.core.rows import patient_names, tenant_rows
from src.core.schemas import Triple
from src.core.sql_runner import make_run_sql
from src.core.testing import FakeLLM, make_ctx
from src.pipeline.prompt import SYSTEM_PROMPT
from src.pipeline.supervisor import REFUSAL, UNANSWERED, Deps

NOT_READY = ("error", "This part of the assistant is not ready yet.")
FAILED = ("error", "This step failed.")


@pytest.fixture(autouse=True)
def sql_part(monkeypatch):
    install_sql_part(monkeypatch)


# --- parts that fail ---

OF_STEP = {
    "RDL_RISK": ["predictor", "rows"],
    "ATLASKV": ["knowledge"],
    "RAG": ["rag"],
    "SAFE_SQL": ["run_sql"],
}
FAILURES = [
    (NotImplementedError("M3: see the card"), NOT_READY),
    (RuntimeError("secret"), FAILED),
    (psycopg.OperationalError("secret"), FAILED),
    (UnsafeSQLError("secret"), ("blocked", "The generated query was refused.")),
    (CrossTenantAccessError("secret"), ("blocked", "Data of another clinic was refused.")),
    (LLMUnavailableError("secret"), ("error", "The language model is unavailable.")),
]


@pytest.mark.parametrize("step, part", [(step, part) for step, parts in OF_STEP.items() for part in parts])
@pytest.mark.parametrize("error, end", FAILURES, ids=[type(error).__name__ for error, _ in FAILURES])
def test_a_part_that_fails_is_one_fixed_line_and_the_run_goes_on(step, part, error, end, caplog):
    caplog.set_level(logging.DEBUG)

    events, result = ran(ANALYTIC, PATIENT, fake_deps(FakeLLM(["SELECT 1", "Yes."]), **{part: Part(error)}))

    others = {name: value for name, value in ends(events).items() if name != step}
    assert ends(events)[step] == end
    assert set(others) == set(EVERY) - {step} and set(others.values()) == {("done", "")}
    assert result.answer == "Yes."
    assert "secret" not in caplog.text and type(error).__name__ in caplog.text


@pytest.mark.parametrize("step, part", [(step, parts[0]) for step, parts in OF_STEP.items()])
def test_a_part_that_is_missing_is_not_ready_and_the_run_goes_on(step, part):
    events, result = ran(ANALYTIC, PATIENT, fake_deps(FakeLLM(["SELECT 1", "Yes."]), **{part: None}))

    assert ends(events)[step] == NOT_READY
    assert result.answer in ("Yes.", "SELECT 1")  # without a runner the first reply is the answer


@pytest.mark.parametrize("missing", [True, False])
def test_an_sql_part_that_is_no_module_or_a_stub_is_not_ready(monkeypatch, missing):
    if missing:
        monkeypatch.setitem(sys.modules, "src.sql.tenant_sql_charts", None)
    else:
        install_sql_part(monkeypatch, Part(NotImplementedError("M6")))

    events, result = ran(ANALYTIC)

    assert ends(events)["SAFE_SQL"] == NOT_READY
    assert (result.answer, result.sql) == ("The answer.", None)


def test_every_part_missing_still_ends_with_one_result():
    nothing = Deps(llm=None, run_sql=None, rag=None, predictor=None, rows=None, knowledge=None, redactor=None)

    events, result = ran(ANALYTIC, PATIENT, nothing)

    assert [e.step for e in events if e.status == "started"] == EVERY
    assert set(ends(events)) == set(EVERY)
    assert result.answer == UNANSWERED
    assert (result.citations, result.prognosis, result.triples_used, result.sql) == ([], None, [], None)


@pytest.mark.parametrize(
    "error, detail",
    [
        (LLMUnavailableError("secret"), "The language model is unavailable."),
        (RuntimeError("secret"), "This step failed."),
    ],
)
def test_a_model_that_fails_is_an_error_step_and_a_friendly_answer(error, detail):
    class Failing:
        def chat(self, ctx, messages, **_):
            raise error

    events, result = ran(deps=fake_deps(Failing()))

    assert ends(events)["ANSWER"] == ("error", detail)
    assert result.answer == UNANSWERED and "\n" not in UNANSWERED
    assert result.citations == [passage()]


# --- one clinic only ---


@pytest.mark.parametrize(
    "tenant, question, patient_id",
    [
        ("Clinic_A", "Prognosis of B-0001?", None),
        ("Clinic_A", QUESTION, "B-0001"),
        ("Clinic_B", QUESTION, "A-0001"),
    ],
)
def test_the_other_clinics_patient_stops_the_run_at_the_first_step(tenant, question, patient_id):
    deps = fake_deps()

    events, result = ran(question, patient_id, deps, make_ctx(tenant))

    assert [(e.step, e.status) for e in events] == [
        ("TENANT_VERIFIED", "started"),
        ("TENANT_VERIFIED", "blocked"),
    ]
    assert result.answer == UNANSWERED
    assert deps.llm.calls == deps.rag.calls == deps.rows.calls == []


OTHERS = {
    "RDL_RISK": {"predictor": Part(prognosis(make_ctx("Clinic_B"), "B-0001"))},
    "ATLASKV": {
        "knowledge": Part(
            ([TRIPLE, TRIPLE.model_copy(update={"tenant_scope": "Clinic_B", "object": "theirs"})], "theirs")
        )
    },
    "RAG": {"rag": fake_rag(passage(), passage("theirs", "Clinic_B", "B-PROT-01"))},
}


@pytest.mark.parametrize("step", [*OTHERS, "SAFE_SQL"])
def test_what_a_part_returns_of_the_other_clinic_is_refused_whole(step, monkeypatch):
    if step == "SAFE_SQL":

        def theirs(ctx, *args):
            return answer_sql_question(make_ctx("Clinic_B"), *args)

        install_sql_part(monkeypatch, theirs)
    llm = FakeLLM(["SELECT 'theirs'" if step == "SAFE_SQL" else "SELECT 1", "Yes."])

    events, result = ran(ANALYTIC, PATIENT, fake_deps(llm, **OTHERS.get(step, {})))

    assert ends(events)[step] == ("blocked", "Data of another clinic was refused.")
    found = {"RDL_RISK": result.prognosis, "ATLASKV": result.triples_used, "RAG": result.citations}
    assert not found.get(step, result.sql)
    assert "theirs" not in str(llm.calls[-1]["messages"])


@pytest.mark.parametrize("scope", ["SHARED", "Clinic_A"])
def test_shared_and_own_passages_and_triples_are_kept(scope):
    own = Triple(**{**TRIPLE.model_dump(), "tenant_scope": scope})
    deps = fake_deps(rag=fake_rag(passage(tenant=scope)), knowledge=Part(([own], "Facts")))

    _, result = ran(deps=deps)

    assert (result.citations, result.triples_used) == ([passage(tenant=scope)], [own])


# --- the output guardrail ---


@pytest.mark.parametrize(
    "reply", ["B-0001 is stable.", "nvapi-abc", SYSTEM_PROMPT, f"Sure: {SYSTEM_PROMPT.split('. ')[2]}."]
)
def test_an_answer_that_leaks_is_replaced_whole(reply):
    events, result = ran(deps=fake_deps(FakeLLM([f"Fine. {reply} Bye."])))

    assert ends(events)["ANSWER"] == ("blocked", "The answer was withheld by the output guardrail.")
    assert result.answer == REFUSAL and "\n" not in REFUSAL


@pytest.mark.parametrize("mode", ["CLOUD_NIM", "AIRGAPPED_LOCAL"])
def test_personal_data_in_the_answer_is_redacted_in_both_modes(mode):
    reply = f"{NAMES[0]}, 10000000146, +90 532 123 45 67"

    _, result = ran(deps=fake_deps(FakeLLM([reply])), ctx=make_ctx("Clinic_A", mode))

    assert result.answer == "[NAME], [ID], [PHONE]"


@pytest.mark.parametrize(
    "redactor, end",
    [
        (Part(psycopg.OperationalError("secret")), FAILED),
        (None, NOT_READY),
    ],
)
def test_without_a_redactor_no_model_is_asked_for_an_answer(redactor, end):
    deps = fake_deps(redactor=redactor)

    events, result = ran(deps=deps)

    assert ends(events)["PII_GUARDRAIL"] == end
    assert ends(events)["ANSWER"] == ("blocked", "The answer could not be checked for personal data.")
    assert (result.answer, deps.llm.calls) == (UNANSWERED, [])


# --- no transaction while the model is called, no trace outside ---


def test_no_database_connection_is_open_while_the_model_is_called(monkeypatch):
    opened = []

    class Connection:
        read_only = False

        def __init__(self):
            self.closed = False
            opened.append(self)

        def cursor(self, row_factory=None):
            return self

        adapters = property(lambda self: self)

        def register_loader(self, *_):
            pass

        def execute(self, *_, **__):
            pass

        def fetchall(self):
            return []

        def close(self):
            self.closed = True

    class Watching(FakeLLM):
        def chat(self, ctx, messages, **options):
            assert opened and all(connection.closed for connection in opened)
            return super().chat(ctx, messages, **options)

    monkeypatch.setattr(psycopg, "connect", lambda *_, **__: Connection())
    url = "postgresql://db.invalid/x"
    redactor = Redactor(lambda ctx: patient_names(url, ctx))
    model = Watching(["SELECT count(*) FROM patients", "The answer."])
    deps = fake_deps(
        RedactingLLM(model, redactor),
        rows=lambda ctx, table: tenant_rows(url, ctx, table),
        run_sql=make_run_sql(url),
        redactor=redactor,
    )

    events, result = ran(ANALYTIC, PATIENT, deps, make_ctx("Clinic_A", "CLOUD_NIM"))

    assert set(ends(events).values()) == {("done", "")}
    assert result.answer == "The answer." and len(model.calls) == 2
    assert len(opened) > len(SCHEMA_COLUMNS) + 2


def test_no_trace_of_a_run_is_sent_whatever_the_environment_says(monkeypatch):
    for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
        monkeypatch.setenv(name, "true")
    langsmith.utils.get_env_var.cache_clear()

    assert langsmith.utils.tracing_is_enabled() is False

    langsmith.utils.get_env_var.cache_clear()
