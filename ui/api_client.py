"""HTTP client the Streamlit UI uses to call the AegisMed-4M gateway (docs/contracts/api.md).

Owner: M7. What each method must do, and the acceptance tests that check it, are in docs/tasks/M7.md.

Each call opens its own short-lived httpx client and closes it when the call ends, so a client built for one
clinic never keeps a connection, a header or any state that a later call for the other clinic could reuse.
"""

from collections.abc import Iterable, Iterator
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from src.core.schemas import (
    ClinicalQueryResponse,
    LabExtractionResult,
    Mode,
    PipelineStepEvent,
    SQLChartResponse,
    TenantID,
)

# A model answer can take a while, and the event stream may pause between two pipeline steps.
TIMEOUT = httpx.Timeout(connect=5.0, read=180.0, write=60.0, pool=5.0)

# Image types by file signature: the gateway judges an upload by its bytes, the name only labels it.
IMAGE_SIGNATURES = {b"\x89PNG\r\n\x1a\n": "image/png", b"\xff\xd8\xff": "image/jpeg"}


class ApiError(Exception):
    """A request the gateway refused or could not answer. `detail` is one friendly line the UI can show."""

    def __init__(self, detail: str, status_code: int | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


class ApiClient:
    """Calls the gateway for one clinic and one mode; every request carries X-Tenant-ID."""

    def __init__(self, base_url: str, tenant_id: TenantID, mode: Mode) -> None:
        self.base_url = base_url.rstrip("/")
        self.tenant_id = tenant_id
        self.mode = mode

    def query(
        self, question: str, patient_id: str | None = None
    ) -> Iterator[PipelineStepEvent | ClinicalQueryResponse]:
        """POST /api/query: yields each step event as it streams in, then the final response."""
        body: dict[str, str] = {"question": question}
        if patient_id is not None:
            body["patient_id"] = patient_id
        try:
            with (
                self._http() as http,
                http.stream("POST", "/api/query", json=body, headers={"X-Mode": self.mode}) as response,
            ):
                _raise_for_status(response)
                yield from _read_events(_lines(response.iter_bytes()))
        except httpx.InvalidURL as error:  # not an httpx.HTTPError
            raise ApiError(self._invalid_url()) from error
        except httpx.HTTPError as error:
            raise ApiError(self._unreachable()) from error

    def lab_report(self, image_bytes: bytes, filename: str, method: str) -> LabExtractionResult:
        """POST /api/lab-report: uploads one lab-report image, read with method VLM_NIM or OCR_LLM."""
        upload = {"file": (filename, image_bytes, _image_type(image_bytes))}
        response = self._post("/api/lab-report", params={"method": method}, files=upload)
        return _parse(LabExtractionResult, response)

    def sql(self, question: str) -> SQLChartResponse:
        """POST /api/sql: the SQL explorer's rows and chart for the question."""
        response = self._post("/api/sql", json={"question": question})
        return _parse(SQLChartResponse, response)

    def _http(self) -> httpx.Client:
        """A new client for one call; the clinic goes in the default headers, so it is sent exactly once."""
        return httpx.Client(base_url=self.base_url, headers={"X-Tenant-ID": self.tenant_id}, timeout=TIMEOUT)

    def _post(self, path: str, **request: Any) -> httpx.Response:
        try:
            with self._http() as http:
                response = http.post(path, **request)
        except httpx.InvalidURL as error:  # not an httpx.HTTPError
            raise ApiError(self._invalid_url()) from error
        except httpx.HTTPError as error:
            raise ApiError(self._unreachable()) from error
        _raise_for_status(response)
        return response

    def _invalid_url(self) -> str:
        return f"The gateway address {self.base_url!r} is not a valid URL. Check API_URL."

    def _unreachable(self) -> str:
        return f"The AegisMed gateway at {self.base_url} could not be reached. Is it running?"


def _raise_for_status(response: httpx.Response) -> None:
    """Raises ApiError with the gateway's one-line `detail` for any reply that is not a success."""
    if response.is_success:
        return
    response.read()
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if not isinstance(detail, str) or not detail.strip():
        detail = f"The gateway answered with HTTP {response.status_code}."
    raise ApiError(detail, response.status_code)


def _parse[Model: BaseModel](model: type[Model], response: httpx.Response) -> Model:
    try:
        return model.model_validate_json(response.content)
    except ValidationError as error:
        raise ApiError("The gateway sent a reply the app cannot read.", response.status_code) from error


def _image_type(image_bytes: bytes) -> str:
    for signature, mime in IMAGE_SIGNATURES.items():
        if image_bytes.startswith(signature):
            return mime
    return "application/octet-stream"


def _lines(chunks: Iterable[bytes]) -> Iterator[str]:
    """The text lines of a byte stream as they complete, for CRLF or LF line ends, decoded as UTF-8.

    Lines are split at LF only, with a CR before it removed. That keeps a CR that ends one chunk until its LF
    arrives, and never splits inside the JSON of an event: a model's answer may hold characters such as U+2028
    that str.splitlines (and so httpx's iter_lines) would treat as line ends.
    """
    pending = b""
    for chunk in chunks:
        pending += chunk
        *complete, pending = pending.split(b"\n")
        for line in complete:
            yield _decode(line)
    if pending:
        yield _decode(pending)


def _decode(line: bytes) -> str:
    try:
        return line.removesuffix(b"\r").decode("utf-8")
    except UnicodeDecodeError as error:
        raise ApiError("The gateway sent text that is not UTF-8.") from error


def _read_events(lines: Iterable[str]) -> Iterator[PipelineStepEvent | ClinicalQueryResponse]:
    """Server-Sent Events: yields each `step` event as soon as its blank line arrives, then the `result`."""
    event, data = "message", []
    for line in lines:
        if line.startswith(":"):
            continue  # keep-alive comment
        if line:
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "event":
                event = value
            elif field == "data":
                data.append(value)
            continue
        if data and event in ("step", "result"):
            model = PipelineStepEvent if event == "step" else ClinicalQueryResponse
            item = _validate_event(model, "\n".join(data))
            yield item
            if isinstance(item, ClinicalQueryResponse):
                return
        event, data = "message", []
    raise ApiError("The answer stream ended before its result arrived.")


def _validate_event[Model: BaseModel](model: type[Model], data: str) -> Model:
    try:
        return model.model_validate_json(data)
    except ValidationError as error:
        raise ApiError("The gateway sent an event the app cannot read.") from error
