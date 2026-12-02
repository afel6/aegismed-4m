"""POST /api/query as a stream: its framing, its order, its errors and a client that goes away."""

import asyncio
import json
import logging
import re
import threading
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from gateway_client import PII, PII_VALUES, QUESTION, ask, detail, gateway_environment, headers, streamed
from model_server import HANG_S
from pipeline_fakes import (
    ANALYTIC,
    EVERY,
    Gate,
    Part,
    ends,
    fake_deps,
    fake_run_sql,
    install_sql_part,
    passage,
    prognosis,
)

from src.api import app as app_module
from src.api.app import create_app
from src.core.errors import CrossTenantAccessError, LLMUnavailableError
from src.core.llm_router import LLMRouter
from src.core.schemas import ClinicalQueryResponse, PipelineStepEvent
from src.core.testing import FakeLLM
from src.pipeline.supervisor import UNANSWERED

BODY = {"question": ANALYTIC, "patient_id": "A-0001"}


@pytest.fixture(autouse=True)
def environment(monkeypatch, tmp_path):
    with gateway_environment(monkeypatch, tmp_path):
        install_sql_part(monkeypatch)
        yield monkeypatch


def app_with(llm=None, **parts):
    """The gateway with working parts; a keyword replaces one."""
    app = create_app(llm=llm or FakeLLM(["SELECT 1", "The answer."]))
    app.state.deps = replace(fake_deps(app.state.llm), **parts)
    return app


# --- framing ---


def test_the_stream_is_framed_as_the_contract_says():
    response = ask(TestClient(app_with()), BODY)

    assert response.status_code == 200
    assert response.headers["content-type"] == "text/event-stream"
    step = re.compile(r"event: step\r\ndata: (\{.*\})\r\n\r\n")
    result = re.compile(r"event: result\r\ndata: (\{.*\})\r\n\r\n")
    frames = re.findall(r".*\r\n.*\r\n\r\n", response.text)
    assert "".join(frames) == response.text
    assert all(step.fullmatch(frame) for frame in frames[:-1]) and result.fullmatch(frames[-1])
    started = json.loads(step.fullmatch(frames[0])[1])
    assert list(started) == list(PipelineStepEvent.model_fields)
    assert {**started, "trace_id": ""} == {
        "trace_id": "",
        "tenant_id": "Clinic_A",
        "step": "TENANT_VERIFIED",
        "status": "started",
        "latency_ms": 0.0,
        "mode": "AIRGAPPED_LOCAL",
        "detail": "",
    }
    last = json.loads(result.fullmatch(frames[-1])[1])
    assert list(last) == list(ClinicalQueryResponse.model_fields)
    assert (last["answer"], last["citations"][0]["doc_id"]) == ("The answer.", "PMQA-1")


def test_the_steps_come_in_pipeline_order_and_the_result_repeats_them():
    steps, result = streamed(ask(TestClient(app_with()), BODY))

    assert [(step["step"], step["status"]) for step in steps] == [
        (step, status) for step in EVERY for status in ("started", "done")
    ]
    assert result["events"] == steps


def test_every_event_of_a_request_has_its_trace_id_and_no_other_request_has_it():
    client = TestClient(app_with(FakeLLM(["one", "two"])))
    traces = []

    for _ in range(2):
        steps, result = streamed(ask(client))
        (trace,) = {step["trace_id"] for step in steps} | {result["trace_id"]}
        traces.append(trace)

    assert all(traces) and traces[0] != traces[1]


@pytest.mark.parametrize("char", ["\x85", " ", " ", "\x0b", "\x1c", "\n", "\r", "ş", "\U0001f600"])
def test_a_character_that_some_clients_take_for_a_line_end_stays_inside_its_event(char):
    answer = f"one{char}two"

    response = ask(TestClient(app_with(FakeLLM([answer]))))

    data = [line for line in response.text.splitlines() if line.startswith("data: ")]
    assert json.loads(data[-1].removeprefix("data: "))["answer"] == answer


def test_a_result_with_values_json_does_not_know_is_still_sent():
    rows = [{"value": float("nan"), "high": float("inf"), "big": 10**30}]

    _, result = streamed(ask(TestClient(app_with(run_sql=fake_run_sql(rows))), BODY))

    assert result["sql"]["rows"] == [{"value": None, "high": None, "big": 10**30}]


# --- errors before and after the first event ---


@pytest.mark.parametrize("mode", ["CLOUD_NIM", "AIRGAPPED_LOCAL"])
def test_a_model_that_is_not_ready_is_503_before_any_event(environment, mode):
    asked = []
    environment.setattr(LLMRouter, "ready", lambda self, mode, vision: asked.append((mode, vision)))

    response = ask(TestClient(create_app()), mode=mode)

    assert (response.status_code, detail(response)) == (503, "The language model is unavailable.")
    assert asked == [(mode, False)]


def test_a_model_that_is_ready_is_asked(environment):
    environment.setattr(LLMRouter, "ready", lambda self, mode, vision: True)
    environment.setattr(LLMRouter, "chat", lambda self, ctx, messages, **_: "The answer.")

    _, result = streamed(ask(TestClient(create_app())))

    assert result["answer"] == "The answer."


def test_the_readiness_of_a_given_model_is_not_asked(environment):
    environment.setattr(LLMRouter, "ready", lambda *_, **__: pytest.fail("no ready check"))

    assert ask(TestClient(app_with(FakeLLM(["x"])))).status_code == 200


def test_the_patient_check_comes_before_the_readiness_check(environment):
    environment.setattr(LLMRouter, "ready", lambda *_, **__: pytest.fail("no ready check"))

    assert ask(TestClient(create_app()), {"question": "B-0001"}).status_code == 403


@pytest.mark.parametrize(
    "error, status",
    [(LLMUnavailableError("Asleep."), 503), (CrossTenantAccessError("x"), 403), (RuntimeError("x"), 500)],
)
def test_an_error_before_the_first_event_is_a_status_and_no_stream(environment, error, status):
    def failing(*_):
        raise error
        yield

    environment.setattr(app_module, "run_query", failing)

    response = ask(TestClient(app_with()))

    assert response.status_code == status and detail(response)


def test_a_model_that_fails_after_the_first_event_is_an_error_step_and_a_result():
    steps, result = streamed(ask(TestClient(app_with(FakeLLM([])))))

    assert (steps[-1]["step"], steps[-1]["status"], steps[-1]["detail"]) == (
        "ANSWER",
        "error",
        "The language model is unavailable.",
    )
    assert (result["answer"], result["citations"][0]["text"]) == (UNANSWERED, passage().text)


def test_while_every_part_is_a_stub_the_question_is_still_answered(environment):
    install_sql_part(environment, Part(NotImplementedError("M6")))

    steps, result = streamed(ask(TestClient(create_app(llm=FakeLLM(["The answer."]))), BODY))

    failed = {step["step"] for step in steps if step["status"] == "error"}
    assert failed == {"RDL_RISK", "ATLASKV", "RAG", "SAFE_SQL"}
    assert {step["detail"] for step in steps if step["status"] == "error"} == {
        "This part of the assistant is not ready yet."
    }
    assert result["answer"] == "The answer."


def test_the_database_is_read_for_each_request(environment):
    read = []
    environment.setattr("src.api.deps.tenant_rows", lambda url, ctx, table: read.append(table) or [])
    app = create_app(llm=FakeLLM(["one", "two"]))
    app.state.deps = replace(app.state.deps, predictor=Part(lambda ctx, pid, rows: prognosis(ctx, pid)))
    client = TestClient(app)

    for _ in range(2):
        ask(client, {"question": QUESTION, "patient_id": "A-0001"})

    assert len(read) == 8 and read[:4] == read[4:]


def test_no_log_line_holds_a_question_an_answer_or_a_row(caplog, capfd):
    caplog.set_level(logging.DEBUG)
    llm = FakeLLM([f"SELECT '{PII}'", f"Answer {PII}", f"SELECT '{PII}'"])
    broken = Part(RuntimeError(PII))

    ask(TestClient(app_with(llm, rag=broken)), {"question": f"How many {PII}", "patient_id": "A-0001"})

    out, err = capfd.readouterr()
    for text in (*PII_VALUES, "A-0001", "SELECT", "How many", "month"):
        assert text not in caplog.text + out + err
    assert "RAG failed: RuntimeError" in caplog.text


# --- while the stream runs ---


class Call:
    """One request to the app without a server, so that its body can be seen while it is sent. A client that
    `reads_until` a text takes nothing after it."""

    def __init__(self, app, path, body=None, reads_until=None):
        self._app, self._path, self._reads_until = app, path, reads_until
        self._body = b"" if body is None else json.dumps(body).encode()
        self._read = False
        self.gone = asyncio.Event()
        self.sent, self.came = [], asyncio.Condition()

    async def run(self):
        sent = {"content-type": "application/json", **headers()}
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST" if self._body else "GET",
            "scheme": "http",
            "path": self._path,
            "raw_path": self._path.encode(),
            "root_path": "",
            "query_string": b"",
            "headers": [(name.lower().encode(), value.encode()) for name, value in sent.items()],
        }
        await self._app(scope, self._receive, self._send)

    async def _receive(self):
        if not self._read:
            self._read = True
            return {"type": "http.request", "body": self._body, "more_body": False}
        await self.gone.wait()
        return {"type": "http.disconnect"}

    async def _send(self, message):
        async with self.came:
            self.sent.append(message)
            self.came.notify_all()
        if self._reads_until and self._reads_until in self.text():
            await asyncio.Event().wait()

    def text(self):
        return b"".join(message.get("body", b"") for message in self.sent).decode()

    async def until(self, text):
        async with self.came:
            await asyncio.wait_for(self.came.wait_for(lambda: text in self.text()), HANG_S)


RAG_STARTED = '"step":"RAG","status":"started"'
RAG_DONE = '"step":"RAG","status":"done"'


def held_at_retrieval(llm):
    """An app whose retrieval waits at a gate."""
    gate = Gate()
    return app_with(llm, rag=Part(gate.wait)), gate


def test_an_event_is_sent_as_it_happens_and_other_requests_are_answered_meanwhile():
    app, gate = held_at_retrieval(FakeLLM(["The answer."]))

    async def scenario():
        call, health = Call(app, "/api/query", {"question": QUESTION}), Call(app, "/api/health")
        running = asyncio.create_task(call.run())
        await call.until(RAG_STARTED)
        await asyncio.wait_for(health.run(), HANG_S)
        assert health.sent[0]["status"] == 200
        assert '"ANSWER"' not in call.text() and not running.done() and not gate.expired
        gate.open()
        await asyncio.wait_for(running, HANG_S)
        return call

    call = asyncio.run(scenario())

    assert "event: result" in call.text()
    assert call.sent[-1] == {"type": "http.response.body", "body": b"", "more_body": False}


@pytest.mark.parametrize("step_goes_on, reads_until", [(True, None), (False, None), (True, RAG_STARTED)])
def test_a_client_that_goes_away_leaves_no_step_and_no_thread_running(step_goes_on, reads_until):
    llm = FakeLLM(["never asked"])
    app, gate = held_at_retrieval(llm)

    async def scenario():
        call = Call(app, "/api/query", {"question": QUESTION}, reads_until)
        health = Call(app, "/api/health")
        running = asyncio.create_task(call.run())
        await call.until(RAG_STARTED)
        call.gone.set()
        await asyncio.sleep(0)
        if step_goes_on:
            await asyncio.wait_for(health.run(), HANG_S)  # waiting for the step blocks no other request
            assert not running.done() and not gate.expired
        gate.open()
        await asyncio.wait_for(running, HANG_S)
        # The threads of the thread pool stay for later requests; those of the run are gone.
        return [t.name for t in threading.enumerate() if t.name.startswith("ThreadPoolExecutor")]

    before = [t.name for t in threading.enumerate() if t.name.startswith("ThreadPoolExecutor")]
    assert asyncio.run(scenario()) == before
    assert llm.calls == []


def test_the_steps_end_in_the_same_order_for_the_client_as_for_the_run():
    steps, result = streamed(ask(TestClient(app_with()), BODY))

    parsed = [PipelineStepEvent.model_validate(step) for step in steps]
    assert list(ends(parsed)) == EVERY
    assert ClinicalQueryResponse.model_validate(result).events == parsed
