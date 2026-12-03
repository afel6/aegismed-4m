"""What the gateway's tests share: a clean environment, requests and the check of an error reply."""

import json
from contextlib import contextmanager

from src.core.settings import Settings, get_settings


def no_retrieval(settings):
    raise NotImplementedError("a client of Qdrant takes half a second to make")


QUESTION = "Why is the readmission risk high?"
TENANT_LINE = "X-Tenant-ID must be exactly Clinic_A or Clinic_B."
OTHER_CLINIC_LINE = "The request names a patient of another clinic."
PII_VALUES = ("10000000146", "+90 532 123 45 67", "ayse.yilmaz@example.com", "Ayşe Yılmaz")
PII = " ".join(PII_VALUES)


@contextmanager
def clean_environment(monkeypatch, tmp_path):
    """No setting in the environment, no .env file in the working folder, an empty cache."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@contextmanager
def gateway_environment(monkeypatch, tmp_path):
    """Only the settings a test sets. The model address is not local, so no model is ever asked, the names of
    the patients come from no database, and the retrieval is not ready."""
    with clean_environment(monkeypatch, tmp_path):
        monkeypatch.setenv("OLLAMA_BASE_URL", "http://model.invalid/v1")
        monkeypatch.setattr("src.api.app.patient_names", lambda url, ctx: ["Ayşe Yılmaz"])
        monkeypatch.setattr("src.api.deps._rag", no_retrieval)
        yield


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


def streamed(response):
    """The stream's step events and its one result, which ends it, as JSON objects."""
    assert (response.status_code, response.headers["content-type"]) == (200, "text/event-stream")
    blocks = [block for block in response.text.split("\r\n\r\n") if block and not block.startswith(":")]
    events = []
    for block in blocks:
        kind, data = block.split("\r\n")
        events.append((kind.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    *steps, (last, result) = events
    assert {kind for kind, _ in steps} == {"step"} and last == "result"
    return [step for _, step in steps], result
