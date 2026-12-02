import logging

import pytest
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from gateway_client import OTHER_CLINIC_LINE, PII, TENANT_LINE, ask, clean_environment, detail, headers

from src.api import app as app_module
from src.api.app import create_app
from src.core.errors import (
    AegisError,
    CrossTenantAccessError,
    LLMUnavailableError,
    TenantError,
    UnsafeSQLError,
    VisionParseError,
)
from src.core.testing import FakeLLM


@pytest.fixture(autouse=True)
def environment(monkeypatch, tmp_path):
    with clean_environment(monkeypatch, tmp_path):
        yield monkeypatch


@pytest.fixture
def client():
    return TestClient(create_app(llm=FakeLLM([])))


def raising(error):
    """A client of an app with one more route, which raises `error`."""
    app = create_app(llm=FakeLLM([]))

    @app.get("/raise")
    def route():
        raise error

    return TestClient(app)


@pytest.mark.parametrize(
    "error, status, line",
    [
        (TenantError("secret"), 400, TENANT_LINE),
        (CrossTenantAccessError("B-0001 secret"), 403, OTHER_CLINIC_LINE),
        (VisionParseError("secret reply"), 422, "The lab report could not be read."),
        (UnsafeSQLError("Only one SELECT is allowed."), 422, "Only one SELECT is allowed."),
        (LLMUnavailableError("The model is asleep."), 503, "The model is asleep."),
        (
            type("SlowModelError", (LLMUnavailableError,), {})("The model is asleep."),
            503,
            "The model is asleep.",
        ),
        (AegisError("secret"), 500, "Something went wrong. Please try again."),
        (RuntimeError("secret"), 500, "Something went wrong. Please try again."),
        (KeyError("secret"), 500, "Something went wrong. Please try again."),
    ],
)
def test_each_error_gets_its_status_and_one_line(error, status, line):
    response = raising(error).get("/raise", headers=headers())

    assert (response.status_code, detail(response)) == (status, line)


def test_an_unexpected_error_is_one_log_line_without_its_text(caplog, capfd):
    caplog.set_level(logging.DEBUG)

    raising(RuntimeError(f"SELECT {PII}")).get("/raise", headers=headers())

    (record,) = [record for record in caplog.records if record.name == app_module.__name__]
    assert record.levelno == logging.ERROR and record.exc_info is None
    assert record.getMessage().startswith("request failed: RuntimeError at test_app_errors.py:")
    assert "\n" not in record.getMessage()
    out, err = capfd.readouterr()
    for text in (*PII.split(), "SELECT"):
        assert text not in caplog.text + out + err


def test_an_error_after_the_reply_began_ends_the_reply_and_is_logged(caplog):
    app = create_app(llm=FakeLLM([]))

    def chunks():
        yield "first"
        raise RuntimeError("secret")

    @app.get("/stream")
    def stream():
        return StreamingResponse(chunks())

    response = TestClient(app).get("/stream", headers=headers())

    assert (response.status_code, response.text) == (200, "first")
    assert "request failed: RuntimeError" in caplog.text and "secret" not in caplog.text


def test_no_log_line_holds_a_question_or_an_id(client, caplog, capfd):
    caplog.set_level(logging.DEBUG)

    ask(client, {"question": f"A-0001 {PII}"})
    ask(client, {"question": f"B-0001 {PII}"})
    ask(client, {"question": PII * 100})

    out, err = capfd.readouterr()
    for text in (*PII.split(), "A-0001", "B-0001"):
        assert text not in caplog.text + out + err


@pytest.mark.parametrize("method, path, status", [("GET", "/api/other", 404), ("GET", "/api/query", 405)])
def test_an_unknown_path_or_method_is_one_line(client, method, path, status):
    response = client.request(method, path, headers=headers())

    assert response.status_code == status
    assert detail(response)


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_only_the_contracts_endpoints_are_served(client, path):
    assert client.get(path, headers=headers()).status_code == 404
