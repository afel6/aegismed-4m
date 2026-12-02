"""POST /api/sql and POST /api/lab-report."""

import sys
from dataclasses import replace
from datetime import date

import pytest
from fastapi.testclient import TestClient
from gateway_client import OTHER_CLINIC_LINE, PII, TENANT_LINE, detail, gateway_environment, headers
from pipeline_fakes import Part, answer_sql_question, fake_run_sql, install_parts, install_sql_part

from src.api.app import create_app
from src.core.errors import LLMUnavailableError, UnsafeSQLError, VisionParseError
from src.core.schemas import Biomarker, LabExtractionResult
from src.core.testing import FakeLLM, make_ctx

NOT_READY = "This part of the assistant is not ready yet."
UNEXPECTED = "Something went wrong. Please try again."
QUESTION = "How many admissions per month in 2026?"
MAX_IMAGE = 5 * 1024 * 1024
PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(autouse=True)
def environment(monkeypatch, tmp_path):
    with gateway_environment(monkeypatch, tmp_path):
        yield monkeypatch


@pytest.fixture
def llm():
    return FakeLLM(["SELECT 1"])


@pytest.fixture
def client(llm):
    return TestClient(create_app(llm=llm))


def ask_sql(client, body=None, tenant="Clinic_A"):
    return client.post(
        "/api/sql", json={"question": QUESTION} if body is None else body, headers=headers(tenant)
    )


def send_lab(client, image=PNG, tenant="Clinic_A", method="OCR_LLM"):
    params = {} if method is None else {"method": method}
    files = None if image is None else {"file": ("report.png", image, "image/png")}
    return client.post("/api/lab-report", params=params, files=files, headers=headers(tenant))


def lab_result(ctx, method="OCR_LLM", patient_ref="A-0007"):
    return LabExtractionResult(
        tenant_id=ctx.tenant_id,
        patient_ref=patient_ref,
        report_date=date(2026, 11, 28),
        biomarkers=[Biomarker(name="HbA1c", value=6.1, unit="%", flag="HIGH")],
        method=method,
        latency_ms=12.5,
    )


def install_lab_part(monkeypatch, part):
    monkeypatch.setattr("src.vision.vision_parser.parse_lab_report", part)
    return part


# --- sql ---


@pytest.mark.parametrize("tenant", ["Clinic_A", "Clinic_B"])
def test_a_sql_question_is_answered_with_the_parts_response(environment, llm, client, tenant):
    environment.setattr(client.app.state, "deps", _with_rows(client, [{"n": 3, "day": date(2026, 1, 2)}]))
    install_sql_part(environment)

    response = ask_sql(client, tenant=tenant)

    assert (response.status_code, response.headers["content-type"]) == (200, "application/json")
    assert response.json() == {
        "tenant_id": tenant,
        "question": QUESTION,
        "sql_executed": "SELECT 1",
        "chart_type": "table",
        "labels": [],
        "datasets": [],
        "rows": [{"n": 3, "day": "2026-01-02"}],
    }
    (call,) = llm.calls
    assert (call["ctx"].tenant_id, call["ctx"].mode) == (tenant, "AIRGAPPED_LOCAL")


def _with_rows(client, rows):
    return replace(client.app.state.deps, run_sql=fake_run_sql(rows))


def test_values_json_does_not_know_are_sent_as_null(environment, client):
    environment.setattr(
        client.app.state, "deps", _with_rows(client, [{"a": float("nan"), "b": float("-inf")}])
    )
    install_sql_part(environment)

    assert ask_sql(client).json()["rows"] == [{"a": None, "b": None}]


def test_the_other_endpoints_do_not_read_x_mode(environment, client):
    part = Part(lambda ctx, *_: answer_sql_question(ctx, "q", FakeLLM(["SELECT 1"]), fake_run_sql()))
    install_sql_part(environment, part)
    sent = {**headers(), "X-Mode": "nonsense"}

    response = client.post("/api/sql", json={"question": QUESTION}, headers=sent)

    assert response.status_code == 200
    assert part.calls[0][0].mode == "AIRGAPPED_LOCAL"


@pytest.mark.parametrize("body", [{}, {"question": None}, {"question": 5}, [], "text"])
def test_an_invalid_sql_body_is_422(client, body):
    response = ask_sql(client, body)

    assert response.status_code == 422 and detail(response)


@pytest.mark.parametrize("question", ["", " ", "q" * 3000])
def test_any_string_is_a_sql_question(environment, client, question):
    part = Part(UnsafeSQLError("The query was refused."))
    install_sql_part(environment, part)

    response = ask_sql(client, {"question": question})

    assert (response.status_code, detail(response)) == (422, "The query was refused.")
    assert part.calls[0][1] == question


@pytest.mark.parametrize(
    "error, status, line",
    [
        (UnsafeSQLError("Only one SELECT is allowed."), 422, "Only one SELECT is allowed."),
        (LLMUnavailableError("The model is asleep."), 503, "The model is asleep."),
        (NotImplementedError("M6: see the card"), 500, NOT_READY),
        (RuntimeError("secret"), 500, UNEXPECTED),
    ],
)
def test_an_error_of_the_sql_part_is_its_status_and_one_line(environment, client, error, status, line):
    install_sql_part(environment, Part(error))

    response = ask_sql(client)

    assert (response.status_code, detail(response)) == (status, line)


def test_the_sql_part_missing_is_500_not_ready_but_the_checks_come_first(environment, client, caplog):
    environment.setitem(sys.modules, "src.sql.tenant_sql_charts", None)

    response = ask_sql(client)

    assert (response.status_code, detail(response)) == (500, NOT_READY)
    assert "request failed: ModuleNotFoundError at app.py:" in caplog.text
    assert ask_sql(client, {"question": "Labs of B-0001"}).status_code == 403


@pytest.mark.parametrize("tenant, status", [("Clinic_A", 403), ("Clinic_B", 200)])
def test_a_sql_question_about_the_other_clinics_patient_is_403(environment, client, llm, tenant, status):
    install_sql_part(environment)
    environment.setattr(client.app.state, "deps", _with_rows(client, []))

    response = ask_sql(client, {"question": "List the labs of B-0001"}, tenant)

    assert response.status_code == status
    if status == 403:
        assert detail(response) == OTHER_CLINIC_LINE and llm.calls == []


def test_a_sql_answer_for_another_clinic_is_never_sent(environment, client):
    other = make_ctx("Clinic_B")
    install_sql_part(
        environment, lambda ctx, *_: answer_sql_question(other, "q", FakeLLM(["x"]), fake_run_sql())
    )

    response = ask_sql(client)

    assert (response.status_code, detail(response)) == (500, UNEXPECTED)


# --- lab report ---


@pytest.mark.parametrize("method", ["VLM_NIM", "OCR_LLM"])
@pytest.mark.parametrize("tenant", ["Clinic_A", "Clinic_B"])
def test_a_lab_report_is_answered_with_the_parts_result(environment, client, method, tenant):
    part = install_lab_part(
        environment, Part(lambda ctx, image, method, llm: lab_result(ctx, method, f"{tenant[-1]}-0007"))
    )

    response = send_lab(client, PNG + b"pixels", tenant, method)

    assert (response.status_code, response.headers["content-type"]) == (200, "application/json")
    assert response.json() == {
        "tenant_id": tenant,
        "patient_ref": f"{tenant[-1]}-0007",
        "report_date": "2026-11-28",
        "biomarkers": [{"name": "HbA1c", "value": 6.1, "unit": "%", "flag": "HIGH"}],
        "method": method,
        "latency_ms": 12.5,
    }
    ((ctx, image, asked, llm),) = part.calls
    assert (ctx.tenant_id, ctx.mode, image, asked) == (tenant, "AIRGAPPED_LOCAL", PNG + b"pixels", method)
    assert llm is client.app.state.llm


@pytest.mark.parametrize(
    "patient_ref, status", [("B-0001", 403), ("No. B-0001", 403), ("A-0001", 200), (None, 200)]
)
def test_the_other_clinics_report_is_403(environment, client, patient_ref, status):
    install_lab_part(environment, lambda ctx, *_: lab_result(ctx, patient_ref=patient_ref))

    response = send_lab(client)

    assert response.status_code == status
    if status == 403:
        assert detail(response) == OTHER_CLINIC_LINE


def test_a_lab_result_for_another_clinic_is_never_sent(environment, client):
    install_lab_part(environment, lambda ctx, *_: lab_result(make_ctx("Clinic_B"), patient_ref=None))

    response = send_lab(client)

    assert (response.status_code, detail(response)) == (500, UNEXPECTED)


@pytest.mark.parametrize(
    "error, status, line",
    [
        (VisionParseError("secret reply"), 422, "The lab report could not be read."),
        (LLMUnavailableError("The model is asleep."), 503, "The model is asleep."),
        (NotImplementedError("M4: see the card"), 500, NOT_READY),
        (RuntimeError("secret"), 500, UNEXPECTED),
    ],
)
def test_an_error_of_the_lab_part_is_its_status_and_one_line(environment, client, error, status, line):
    install_lab_part(environment, Part(error))

    response = send_lab(client)

    assert (response.status_code, detail(response)) == (status, line)


def test_the_lab_part_missing_is_500_not_ready_but_the_checks_come_first(environment, client):
    environment.setitem(sys.modules, "src.vision.vision_parser", None)

    response = send_lab(client)

    assert (response.status_code, detail(response)) == (500, NOT_READY)
    assert send_lab(client, PNG.ljust(MAX_IMAGE + 1)).status_code == 422


@pytest.mark.parametrize(
    "method, line",
    [
        (None, "Invalid method: Field required."),
        ("vlm_nim", "Invalid method: Input should be 'VLM_NIM' or 'OCR_LLM'."),
        ("", "Invalid method: Input should be 'VLM_NIM' or 'OCR_LLM'."),
    ],
)
def test_a_method_that_is_not_one_of_the_two_is_422(environment, client, method, line):
    part = install_lab_part(environment, Part(None))

    response = send_lab(client, method=method)

    assert (response.status_code, detail(response)) == (422, line)
    assert part.calls == []


def test_no_file_is_422(environment, client):
    part = install_lab_part(environment, Part(None))

    response = send_lab(client, image=None)

    assert (response.status_code, detail(response)) == (422, "Invalid file: Field required.")
    assert part.calls == []


def test_a_text_in_the_place_of_the_file_is_422_with_a_friendly_line(environment, client):
    part = install_lab_part(environment, Part(None))

    response = client.post(
        "/api/lab-report?method=OCR_LLM",
        data={"file": "secret"},
        files={"other": ("x", b"x")},
        headers=headers(),
    )

    assert (response.status_code, detail(response)) == (422, "Invalid file: must be an uploaded file.")
    assert part.calls == []


@pytest.mark.parametrize("size, status", [(MAX_IMAGE, 200), (MAX_IMAGE + 1, 422), (MAX_IMAGE + 200_000, 422)])
def test_an_image_is_at_most_5_mib(environment, client, size, status):
    part = install_lab_part(environment, Part(lambda ctx, *_: lab_result(ctx)))

    response = send_lab(client, PNG.ljust(size, b"\0"))

    assert response.status_code == status
    assert [len(call[1]) for call in part.calls] == ([size] if status == 200 else [])
    if status == 422:
        assert detail(response) == "Invalid file: must be at most 5 MiB."


@pytest.mark.parametrize("path", ["/api/lab-report?method=x", "/api/sql"])
def test_a_bad_tenant_comes_before_any_other_problem(client, path):
    response = client.post(path, content=b"\xff", headers={**headers("Clinic_C"), "content-type": "x/y"})

    assert (response.status_code, detail(response)) == (400, TENANT_LINE)


def test_the_model_the_sql_part_is_given_redacts_for_the_cloud(environment, llm):
    environment.setenv("MODE", "CLOUD_NIM")
    install_sql_part(environment)
    app = install_parts(create_app(llm=llm))

    assert ask_sql(TestClient(app), {"question": f"Who is {PII}?"}).status_code == 200
    assert llm.calls[0]["messages"] == [{"role": "user", "content": "Who is [ID] [PHONE] [EMAIL] [NAME]?"}]


def test_the_model_a_lab_part_is_given_redacts_for_the_cloud(environment, llm):
    environment.setenv("MODE", "CLOUD_NIM")

    def part(ctx, image, method, model):
        model.chat(ctx, [{"role": "user", "content": "Ayşe Yılmaz 10000000146"}])
        return lab_result(ctx)

    install_lab_part(environment, part)

    assert send_lab(TestClient(create_app(llm=llm))).status_code == 200
    assert llm.calls[0]["messages"] == [{"role": "user", "content": "[NAME] [ID]"}]
