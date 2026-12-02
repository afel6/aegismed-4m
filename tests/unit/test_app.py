import asyncio
import logging

import pytest
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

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
from src.core.llm_router import LLMRouter
from src.core.settings import Settings, get_settings
from src.core.testing import FakeLLM, make_ctx

QUESTION = "Why is the readmission risk high?"
BAD_TENANTS = [None, "", "clinic_a", "Clinic_C", "SHARED", "Clinic_A,Clinic_B", "Clinic_A' OR '1'='1"]
TENANT_LINE = "X-Tenant-ID must be exactly Clinic_A or Clinic_B."
OTHER_CLINIC_LINE = "The request names a patient of another clinic."
NOT_READY = "The assistant is not ready yet."
PII = "10000000146 +90 532 123 45 67 ayse.yilmaz@example.com Ayşe Yılmaz"


@pytest.fixture(autouse=True)
def environment(monkeypatch, tmp_path):
    """Only the settings a test sets. The model address is not local, so no model is ever asked."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://model.invalid/v1")
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


@pytest.fixture
def fake():
    return FakeLLM(["unused"])


@pytest.fixture
def client(fake):
    return TestClient(create_app(llm=fake))


def headers(tenant="Clinic_A", mode=None):
    values = {"X-Tenant-ID": tenant, "X-Mode": mode}
    return {name: value for name, value in values.items() if value is not None}


def ask(client, body=None, tenant="Clinic_A", mode=None, **kwargs):
    body = {"question": QUESTION} if body is None else body
    return client.post("/api/query", json=body, headers=headers(tenant, mode), **kwargs)


def detail(response):
    """The reply's one friendly line; the body is exactly {"detail": "<line>"}."""
    body = response.json()
    assert list(body) == ["detail"] and isinstance(body["detail"], str)
    assert body["detail"] and "\n" not in body["detail"]
    assert response.headers["content-type"] == "application/json"
    return body["detail"]


# --- health ---


def test_health_is_200_with_no_header_while_every_part_is_a_stub():
    response = TestClient(create_app()).get("/api/health")

    assert (response.status_code, response.headers["content-type"]) == (200, "application/json")
    assert response.text == '{"status":"ok","mode":"AIRGAPPED_LOCAL","models_loaded":false}'


@pytest.mark.parametrize("ready", [True, False])
@pytest.mark.parametrize("mode", ["CLOUD_NIM", "AIRGAPPED_LOCAL"])
def test_health_asks_whether_the_configured_modes_models_are_ready(environment, mode, ready):
    asked = []
    environment.setenv("MODE", mode)
    environment.setattr(LLMRouter, "ready", lambda self, mode: asked.append(mode) or ready)

    response = TestClient(create_app()).get("/api/health")

    assert response.json() == {"status": "ok", "mode": mode, "models_loaded": ready}
    assert asked == [mode]


def test_a_given_client_is_not_asked_whether_it_is_ready(environment, client, fake):
    environment.setattr(LLMRouter, "ready", lambda self, mode: pytest.fail("no ready check"))

    assert client.get("/api/health").json()["models_loaded"] is True
    assert fake.calls == []


def test_health_ignores_a_bad_tenant_and_a_bad_mode(client):
    assert client.get("/api/health", headers=headers("Clinic_C", "x")).status_code == 200


# --- the tenant check ---


@pytest.mark.parametrize("tenant", BAD_TENANTS)
def test_a_bad_tenant_is_400(client, tenant):
    response = ask(client, tenant=tenant)

    assert (response.status_code, detail(response)) == (400, TENANT_LINE)


@pytest.mark.parametrize(
    "sent",
    [
        {"content": b'{"question": ', "headers": {"content-type": "application/json"}},
        {"content": b"\xff\xfe\xfa", "headers": {"content-type": "application/json"}},
        {"json": {"question": None}},
        {"json": {"question": QUESTION, "patient_id": "B-0001"}},
        {},
    ],
)
def test_a_bad_tenant_is_400_whatever_the_body(client, sent):
    sent = {**sent, "headers": {**sent.get("headers", {}), "X-Tenant-ID": "Clinic_C", "X-Mode": "x"}}

    response = client.post("/api/query", **sent)

    assert (response.status_code, detail(response)) == (400, TENANT_LINE)


@pytest.mark.parametrize(
    "path", ["/api/lab-report?method=OCR_LLM", "/api/sql", "/api/query", "/api/other", "/"]
)
def test_every_path_but_health_needs_a_tenant(client, path):
    response = client.post(path)

    assert (response.status_code, detail(response)) == (400, TENANT_LINE)


@pytest.mark.parametrize("first, second", [("Clinic_A", "Clinic_B"), ("Clinic_A", "Clinic_A")])
def test_two_tenant_headers_are_400(client, first, second):
    response = client.post(
        "/api/query", json={"question": QUESTION}, headers=[("X-Tenant-ID", first), ("X-Tenant-ID", second)]
    )

    assert (response.status_code, detail(response)) == (400, TENANT_LINE)


def test_the_body_is_not_read_before_the_tenant_check(client):
    sent = []

    async def receive():
        raise AssertionError("the body was read")

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/api/query", "headers": [], "query_string": b""}
    asyncio.run(client.app(scope, receive, send))

    assert sent[0]["status"] == 400


# --- X-Mode ---


@pytest.mark.parametrize("mode", ["", "cloud_nim", "LOCAL", "CLOUD_NIM,AIRGAPPED_LOCAL"])
def test_any_other_mode_is_422(client, mode):
    response = ask(client, mode=mode)

    assert response.status_code == 422
    assert detail(response) == "Invalid X-Mode: must be CLOUD_NIM or AIRGAPPED_LOCAL."


def test_two_mode_headers_are_422(client):
    sent = [("X-Tenant-ID", "Clinic_A"), ("X-Mode", "AIRGAPPED_LOCAL"), ("X-Mode", "CLOUD_NIM")]

    assert client.post("/api/query", json={"question": QUESTION}, headers=sent).status_code == 422


@pytest.mark.parametrize("configured", ["CLOUD_NIM", "AIRGAPPED_LOCAL"])
@pytest.mark.parametrize("sent", [None, "CLOUD_NIM", "AIRGAPPED_LOCAL"])
def test_the_header_decides_the_requests_mode_else_the_configured_one(environment, fake, configured, sent):
    environment.setenv("MODE", configured)
    seen = []
    environment.setattr(app_module, "check_patient_ids", lambda ctx, *texts: seen.append(ctx))

    ask(TestClient(create_app(llm=fake)), tenant="Clinic_B", mode=sent)

    (ctx,) = seen
    assert (ctx.tenant_id, ctx.mode) == ("Clinic_B", sent or configured)
    assert ctx.trace_id


# --- the query body ---


@pytest.mark.parametrize("tenant", ["Clinic_A", "Clinic_B"])
@pytest.mark.parametrize("mode", [None, "CLOUD_NIM", "AIRGAPPED_LOCAL"])
def test_a_valid_query_is_503_not_ready(client, fake, tenant, mode):
    response = ask(client, {"question": QUESTION, "patient_id": f"{tenant[-1]}-0001"}, tenant, mode)

    assert (response.status_code, detail(response)) == (503, NOT_READY)
    assert fake.calls == []


@pytest.mark.parametrize(
    "body",
    [
        {"question": "q"},
        {"question": "ş" * 2000},
        {"question": " "},
        {"question": QUESTION, "patient_id": ""},
        {"question": QUESTION, "patient_id": "unknown"},
        {"question": QUESTION, "other": 1},
        {"question": "What does B-PROT-01 say about hepatitis B?"},
        {"question": "SUB-0001", "patient_id": "A-0001"},
    ],
)
def test_every_body_the_contract_allows_passes_validation(client, body):
    response = ask(client, body)

    assert (response.status_code, detail(response)) == (503, NOT_READY)


@pytest.mark.parametrize(
    "body, line",
    [
        ({}, "Invalid question: Field required."),
        ({"question": None}, "Invalid question: Input should be a valid string."),
        ({"question": 5}, "Invalid question: Input should be a valid string."),
        ({"question": ["q"]}, "Invalid question: Input should be a valid string."),
        ({"question": ""}, "Invalid question: String should have at least 1 character."),
        ({"question": "q" * 2001}, "Invalid question: String should have at most 2000 characters."),
        ({"question": "q", "patient_id": None}, "Invalid patient_id: Input should be a valid string."),
        ({"question": "q", "patient_id": 1}, "Invalid patient_id: Input should be a valid string."),
    ],
)
def test_an_invalid_body_is_422_with_one_line(client, body, line):
    response = ask(client, body)

    assert (response.status_code, detail(response)) == (422, line)


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b'{"question": ',
        b"[]",
        b'"text"',
        b"null",
        b"\xff\xfe\xfa",
        b'{"question": "\xff"}',
        b'{"question": "\\ud800"}',
        b"[" * 100_000,
    ],
)
def test_a_body_that_is_no_json_object_is_422(client, content):
    response = client.post(
        "/api/query", content=content, headers={**headers(), "content-type": "application/json"}
    )

    assert response.status_code == 422
    assert detail(response)


def test_a_body_sent_as_another_type_is_422(client):
    sent = {**headers(), "content-type": "text/plain"}

    response = client.post("/api/query", content=b'{"question": "q"}', headers=sent)

    assert response.status_code == 422
    assert detail(response)


def test_a_422_line_never_repeats_the_request(client):
    response = ask(client, {"question": f"{PII} " * 100, "patient_id": ["secret"]})

    assert response.status_code == 422
    for text in (*PII.split(), "secret"):
        assert text not in response.text


# --- patient ids ---


@pytest.mark.parametrize(
    "body",
    [
        {"question": QUESTION, "patient_id": "B-0001"},
        {"question": "Prognosis of B-0001?"},
        {"question": "Prognosis of B-0001?", "patient_id": "A-0001"},
        {"question": "Compare A-0001 with B-12345", "patient_id": "A-0001"},
    ],
)
def test_the_other_clinics_patient_is_403(client, fake, body):
    response = ask(client, body)

    assert (response.status_code, detail(response)) == (403, OTHER_CLINIC_LINE)
    assert "B-" not in response.text
    assert fake.calls == []


def test_the_own_clinics_patient_passes(client):
    body = {"question": "Prognosis of B-0001?", "patient_id": "B-0001"}

    assert ask(client, body, "Clinic_B").status_code == 503
    assert ask(client, body, "Clinic_A").status_code == 403


def test_an_invalid_body_that_names_the_other_clinics_patient_is_422(client):
    assert ask(client, {"question": "", "patient_id": "B-0001"}).status_code == 422
    assert ask(client, {"question": QUESTION, "patient_id": "B-0001"}, mode="x").status_code == 422


# --- errors ---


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
    assert record.getMessage().startswith("request failed: RuntimeError at test_app.py:")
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


# --- the model behind the app ---


def test_a_given_client_sees_no_pii_in_cloud_mode(environment, fake):
    read = []
    environment.setenv("POSTGRES_URL", "postgresql://app@db.invalid/x")
    environment.setattr(
        app_module, "patient_names", lambda url, ctx: read.append((url, ctx.tenant_id)) or ["Ayşe Yılmaz"]
    )
    app = create_app(llm=fake)

    app.state.llm.chat(make_ctx("Clinic_A", "CLOUD_NIM"), [{"role": "user", "content": PII}])

    assert fake.calls[0]["messages"] == [{"role": "user", "content": "[ID] [PHONE] [EMAIL] [NAME]"}]
    assert read == [("postgresql://app@db.invalid/x", "Clinic_A")]


def test_the_configured_router_is_redacted_too(environment):
    sent = []
    environment.setattr(app_module, "patient_names", lambda url, ctx: [])
    environment.setattr(LLMRouter, "chat", lambda self, ctx, messages, **_: sent.append(messages) or "ok")

    create_app().state.llm.chat(
        make_ctx("Clinic_A", "CLOUD_NIM"), [{"role": "user", "content": "10000000146"}]
    )

    assert sent == [[{"role": "user", "content": "[ID]"}]]
