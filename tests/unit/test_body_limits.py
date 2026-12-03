"""How much of a request body the gateway reads."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from gateway_client import OTHER_CLINIC_LINE, TENANT_LINE, detail, gateway_environment, headers

from src.api.app import create_app
from src.core.testing import FakeLLM

LIMIT = 64 * 1024
TOO_LARGE = "The request body is too large."
JSON_PATHS = ["/api/query", "/api/sql"]


@pytest.fixture(autouse=True)
def environment(monkeypatch, tmp_path):
    with gateway_environment(monkeypatch, tmp_path):
        yield monkeypatch


@pytest.fixture
def client():
    return TestClient(create_app(llm=FakeLLM([])))


def body_of(size):
    """A JSON body of `size` bytes that names the other clinic's patient: once it is read it is 403."""
    body = json.dumps({"question": "B-0001"}).encode()
    return body + b" " * (size - len(body))


def in_pieces(content, size=4096):
    """Sent without a content-length."""
    yield from (content[start : start + size] for start in range(0, len(content), size))


def post(client, path, content, **extra):
    sent = {**headers(), "content-type": "application/json", **extra}
    return client.post(path, content=content, headers=sent)


@pytest.mark.parametrize("path", JSON_PATHS)
@pytest.mark.parametrize("sent", [bytes, in_pieces], ids=["at once", "in pieces"])
def test_a_json_body_of_64_kib_is_read(client, path, sent):
    response = post(client, path, sent(body_of(LIMIT)))

    assert (response.status_code, detail(response)) == (403, OTHER_CLINIC_LINE)


@pytest.mark.parametrize("path", JSON_PATHS)
@pytest.mark.parametrize("sent", [bytes, in_pieces], ids=["at once", "in pieces"])
@pytest.mark.parametrize("size", [LIMIT + 1, 20 * LIMIT])
def test_a_larger_json_body_is_422_with_one_line(client, path, sent, size):
    response = post(client, path, sent(body_of(size)))

    assert (response.status_code, detail(response)) == (422, TOO_LARGE)


@pytest.mark.parametrize("path", JSON_PATHS)
@pytest.mark.parametrize("size, status, line", [(LIMIT + 1, 422, TOO_LARGE), (LIMIT, 403, OTHER_CLINIC_LINE)])
@pytest.mark.parametrize("claimed", ["5", "99999999", "nonsense"])
def test_the_content_length_does_not_count(client, path, size, status, line, claimed):
    response = post(client, path, body_of(size), **{"content-length": claimed})

    assert (response.status_code, detail(response)) == (status, line)


@pytest.mark.parametrize("path", JSON_PATHS)
def test_a_large_body_of_another_type_is_422_too(client, path):
    response = post(client, path, body_of(LIMIT + 1), **{"content-type": "text/plain"})

    assert (response.status_code, detail(response)) == (422, TOO_LARGE)


@pytest.mark.parametrize("path", ["/api/query%0A", "/api/sql%0A", "/api/lab-report%0A"])
def test_a_line_break_after_the_path_does_not_lift_the_limit(client, path):
    response = post(client, path, body_of(LIMIT + 1))

    assert (response.status_code, detail(response)) == (422, TOO_LARGE)


def test_a_large_body_is_not_json_that_anybody_parses(client):
    response = post(client, "/api/query", b"[" * (LIMIT + 1))

    assert (response.status_code, detail(response)) == (422, TOO_LARGE)


def test_a_large_body_with_a_bad_tenant_is_400(client):
    response = post(client, "/api/query", body_of(LIMIT + 1), **{"X-Tenant-ID": "Clinic_C"})

    assert (response.status_code, detail(response)) == (400, TENANT_LINE)


class Endless:
    """A body that never ends; `read` counts what was taken of it."""

    def __init__(self, path, begin=b""):
        self.read, self.sent = 0, []
        self._path, self._begin = path, begin

    async def receive(self):
        piece, self._begin = self._begin + b"x" * 65_536, b""
        self.read += len(piece)
        return {"type": "http.request", "body": piece, "more_body": True}

    async def send(self, message):
        self.sent.append(message)

    def run(self, app, content_type):
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": self._path,
            "raw_path": self._path.encode(),
            "root_path": "",
            "query_string": b"method=OCR_LLM",
            "headers": [(b"x-tenant-id", b"Clinic_A"), (b"content-type", content_type)],
        }
        asyncio.run(app(scope, self.receive, self.send))
        return self.sent[0]["status"], json.loads(self.sent[1]["body"])["detail"]


@pytest.mark.parametrize("path", JSON_PATHS)
def test_no_more_than_the_limit_is_read_of_an_endless_json_body(client, path):
    endless = Endless(path)

    assert endless.run(client.app, b"application/json") == (422, TOO_LARGE)
    assert endless.read <= LIMIT + 65_536


def test_no_more_than_the_image_limit_is_read_of_an_endless_upload(client):
    begin = b'--b\r\ncontent-disposition: form-data; name="file"; filename="x.png"\r\n\r\n'
    endless = Endless("/api/lab-report", begin)

    reply = endless.run(client.app, b"multipart/form-data; boundary=b")

    assert reply == (422, "Invalid file: must be at most 5 MiB.")
    assert endless.read <= 5 * 1024 * 1024 + 3 * 65_536


def test_a_client_that_goes_away_while_it_sends_is_no_error(client, caplog):
    sent = []

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/sql",
        "raw_path": b"/api/sql",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"x-tenant-id", b"Clinic_A"), (b"content-type", b"application/json")],
    }
    asyncio.run(client.app(scope, receive, send))

    assert "request failed" not in caplog.text
    assert sent[0]["status"] == 422
