import logging
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from gateway_client import (
    OTHER_CLINIC_LINE,
    PII,
    PII_VALUES,
    TENANT_LINE,
    ask,
    detail,
    gateway_environment,
    headers,
)

from src.api import app as app_module
from src.api.app import create_app
from src.core import settings as settings_module
from src.core.errors import (
    AegisError,
    CrossTenantAccessError,
    LLMUnavailableError,
    TenantError,
    UnsafeSQLError,
    VisionParseError,
)
from src.core.testing import FakeLLM

REPO = Path(__file__).resolve().parents[2]
HANG_S = 120  # only catches a hang


@pytest.fixture(autouse=True)
def environment(monkeypatch, tmp_path):
    with gateway_environment(monkeypatch, tmp_path):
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
    for text in (*PII_VALUES, "SELECT"):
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
    for text in (*PII_VALUES, "A-0001", "B-0001"):
        assert text not in caplog.text + out + err


@pytest.mark.parametrize(
    "method, path, status",
    [("GET", "/api/other", 404), ("GET", "/api/query", 405), ("POST", "/api/query/", 404)],
)
def test_an_unknown_path_or_method_is_one_line(client, method, path, status):
    response = client.request(method, path, headers=headers())

    assert response.status_code == status
    assert detail(response)


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_only_the_contracts_endpoints_are_served(client, path):
    assert client.get(path, headers=headers()).status_code == 404


# --- a start with settings that cannot be used ---

SECRET = "nvapi-secret-key"
BAD_MODE = "Invalid setting MODE: Input should be 'CLOUD_NIM' or 'AIRGAPPED_LOCAL'."
BAD_ENV_FILE = "The .env file could not be read: it must be UTF-8 text that the service may open."


def bad_mode(environment):
    environment.setenv("MODE", SECRET)


def env_file_in_utf_16(environment):
    Path(".env").write_text(f"NVIDIA_NIM_API_KEY={SECRET}", encoding="utf-16")


BAD_STARTS = [(bad_mode, BAD_MODE), (env_file_in_utf_16, BAD_ENV_FILE)]


@pytest.mark.parametrize("make_bad, line", BAD_STARTS)
def test_a_start_with_bad_settings_ends_with_one_line(environment, make_bad, line):
    make_bad(environment)

    with pytest.raises(SystemExit) as raised:
        create_app(llm=FakeLLM([]))

    assert raised.value.code == line  # text as the code: printed to stderr, exit status 1


@pytest.mark.parametrize("make_bad, line", BAD_STARTS)
def test_the_server_prints_that_line_alone_and_stops(environment, make_bad, line):
    make_bad(environment)
    environment.setenv("PYTHONPATH", str(REPO))
    command = [sys.executable, "-m", "uvicorn", "--factory", "src.api.app:create_app", "--port", "0"]

    ended = subprocess.run(command, capture_output=True, text=True, timeout=HANG_S)

    assert (ended.returncode, ended.stdout, ended.stderr.splitlines()) == (1, "", [line])


def test_an_env_file_that_may_not_be_opened_is_the_same_line(environment):
    def no_access():
        raise PermissionError(13, "Permission denied", ".env")

    environment.setattr(settings_module, "Settings", no_access)

    with pytest.raises(SystemExit) as raised:
        create_app()

    assert raised.value.code == BAD_ENV_FILE


def test_any_other_error_at_the_start_keeps_its_name(environment):
    def broken():
        raise ValueError("another problem")

    environment.setattr(settings_module, "Settings", broken)

    with pytest.raises(ValueError, match="^another problem$"):
        create_app()
