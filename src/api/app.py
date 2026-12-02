"""The FastAPI gateway: the tenant check, the errors and the endpoints of docs/contracts/api.md."""

import logging
import traceback
from functools import partial
from pathlib import PurePath
from typing import Annotated, Any, Literal, get_args

from fastapi import Depends, FastAPI, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.api.deps import build_deps
from src.api.stream import event_stream
from src.core.errors import (
    CrossTenantAccessError,
    LLMUnavailableError,
    TenantError,
    UnsafeSQLError,
    VisionParseError,
)
from src.core.llm_router import LLMRouter
from src.core.pii import RedactingLLM, Redactor
from src.core.ports import LLMClient
from src.core.rows import patient_names
from src.core.schemas import LabExtractionResult, Mode, SQLChartResponse, TenantContext
from src.core.settings import settings_or_exit
from src.core.tenancy import check_patient_ids, tenant_context
from src.pipeline.supervisor import run_query

log = logging.getLogger(__name__)

HEALTH_PATH, QUERY_PATH = "/api/health", "/api/query"
SQL_PATH, LAB_PATH = "/api/sql", "/api/lab-report"
MAX_QUESTION_CHARS = 2000
MAX_JSON_BYTES = 64 * 1024
MAX_IMAGE_BYTES = 5 * 1024 * 1024
# What an upload may hold beside the image: the marks and headers of its parts.
MULTIPART_ROOM = 64 * 1024

# The most that is read of a body, and the line for a longer one.
_TOO_LARGE = "The request body is too large."
_IMAGE_TOO_LARGE = "must be at most 5 MiB"
_BODY_LIMITS = {
    QUERY_PATH: (MAX_JSON_BYTES, _TOO_LARGE),
    SQL_PATH: (MAX_JSON_BYTES, _TOO_LARGE),
    LAB_PATH: (MAX_IMAGE_BYTES + MULTIPART_ROOM, f"Invalid file: {_IMAGE_TOO_LARGE}."),
}

# The status of each error and its line; None takes the error's own line, which src/core words.
_NOT_READY = "This part of the assistant is not ready yet."
_ERRORS: dict[type[Exception], tuple[int, str | None]] = {
    TenantError: (400, "X-Tenant-ID must be exactly Clinic_A or Clinic_B."),
    CrossTenantAccessError: (403, "The request names a patient of another clinic."),
    UnsafeSQLError: (422, None),
    VisionParseError: (422, "The lab report could not be read."),
    LLMUnavailableError: (503, None),
    NotImplementedError: (500, _NOT_READY),
    ImportError: (500, _NOT_READY),
}
_UNEXPECTED = "Something went wrong. Please try again."
_UNREADABLE_BODY = "The request body could not be read."


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    # Left out it is None; pydantic does not validate a default, so a null in the body is refused.
    patient_id: str = Field(default=None)


class SqlRequest(BaseModel):
    question: str


class Gateway:
    """Runs before any body is read: the tenant check of every path but health, the limit of the body, and the
    reply to an error that nothing below handled. Such an error is logged by its kind and place only: its text
    can hold data."""

    def __init__(self, app: ASGIApp, mode: Mode) -> None:
        self._app = app
        self._mode = mode

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        begun = False

        async def tracked_send(message: Message) -> None:
            nonlocal begun
            begun = True
            await send(message)

        try:
            await self._serve(scope, receive, tracked_send)
        except Exception as error:
            _log_failure(error)
            if not begun:
                await _reply(500, _UNEXPECTED)(scope, receive, send)

    async def _serve(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["path"] != HEALTH_PATH:
            try:
                ctx = tenant_context(_header(Headers(scope=scope), "x-tenant-id"), self._mode)
            except TenantError as error:
                await _reply(400, str(error))(scope, receive, send)
                return
            scope = {**scope, "state": {**scope.get("state", {}), "ctx": ctx}}
        if scope["path"] in _BODY_LIMITS:
            limit, line = _BODY_LIMITS[scope["path"]]
            whole = await _read_body(receive, limit)
            if whole is None:
                await _reply(422, line)(scope, receive, send)
                return
            receive = whole
        await self._app(scope, receive, send)


def create_app(llm: LLMClient | None = None) -> FastAPI:
    """The gateway; `llm` takes the place of the configured model router and is taken to be ready."""
    settings = settings_or_exit()
    router = LLMRouter(settings)
    # A redirect to the path without its last slash would go to the host the request names.
    app = FastAPI(
        title="AegisMed-4M", openapi_url=None, docs_url=None, redoc_url=None, redirect_slashes=False
    )
    # Every prompt goes through the redactor, a given client's too.
    redactor = Redactor(partial(patient_names, settings.POSTGRES_URL))
    app.state.llm = RedactingLLM(llm or router, redactor)
    app.state.deps = build_deps(settings, app.state.llm, redactor)
    app.add_middleware(Gateway, mode=settings.MODE)
    for kind, (status, line) in _ERRORS.items():
        app.add_exception_handler(kind, partial(_known_error, status, line))
    app.add_exception_handler(RequestValidationError, _invalid_request)
    app.add_exception_handler(HTTPException, _http_error)

    @app.get(HEALTH_PATH)
    def health() -> dict[str, Any]:
        loaded = llm is not None or router.ready(settings.MODE)
        return {"status": "ok", "mode": settings.MODE, "models_loaded": loaded}

    @app.post(QUERY_PATH)
    def query(body: QueryRequest, ctx: Annotated[TenantContext, Depends(_query_context)]) -> Response:
        check_patient_ids(ctx, body.question, body.patient_id or "")
        if llm is None and not router.ready(ctx.mode, vision=False):
            raise LLMUnavailableError("The language model is unavailable.")
        return event_stream(run_query(ctx, body.question, body.patient_id, app.state.deps))

    app.add_api_route(SQL_PATH, _sql, methods=["POST"])
    app.add_api_route(LAB_PATH, _lab_report, methods=["POST"])
    return app


def _sql(request: Request, body: SqlRequest) -> Response:
    ctx, deps = request.state.ctx, request.app.state.deps
    check_patient_ids(ctx, body.question)
    from src.sql.tenant_sql_charts import answer_sql_question  # a part that cannot be imported is not ready

    return _result(ctx, answer_sql_question(ctx, body.question, deps.llm, deps.run_sql))


def _lab_report(request: Request, method: Literal["VLM_NIM", "OCR_LLM"], file: UploadFile) -> Response:
    image = file.file.read(MAX_IMAGE_BYTES + 1)
    if len(image) > MAX_IMAGE_BYTES:
        raise _invalid("body", "file", _IMAGE_TOO_LARGE)
    from src.vision.vision_parser import parse_lab_report  # a part that cannot be imported is not ready

    ctx = request.state.ctx
    report = parse_lab_report(ctx, image, method, request.app.state.llm)
    check_patient_ids(ctx, report.patient_ref or "")
    return _result(ctx, report)


def _result(ctx: TenantContext, result: SQLChartResponse | LabExtractionResult) -> Response:
    if result.tenant_id != ctx.tenant_id:
        raise ValueError("The result belongs to another clinic.")
    return Response(result.model_dump_json(), media_type="application/json")


def _query_context(request: Request) -> TenantContext:
    """The request's context with the mode of X-Mode, when it is sent."""
    ctx: TenantContext = request.state.ctx
    mode = _header(request.headers, "x-mode")
    if mode is None:
        return ctx
    if mode not in get_args(Mode):
        raise _invalid("header", "X-Mode", "must be " + " or ".join(get_args(Mode)))
    return ctx.model_copy(update={"mode": mode})


def _invalid(place: str, field: str, rule: str) -> RequestValidationError:
    return RequestValidationError([{"type": "invalid", "loc": (place, field), "msg": rule}])


async def _read_body(receive: Receive, limit: int) -> Receive | None:
    """A `receive` that gives the whole body at once and then goes on; None for a body over the limit, then
    the rest is not read. The bytes that come count: a content-length can say anything."""
    body, more = bytearray(), True
    while more:
        message = await receive()
        body += message.get("body", b"")
        if len(body) > limit:
            return None
        more = message.get("more_body", False)
    # A client that went away meanwhile is told of as such.
    waiting = [{**message, "body": bytes(body)} if message["type"] == "http.request" else message]

    async def again() -> Message:
        return waiting.pop() if waiting else await receive()

    return again


def _header(headers: Headers, name: str) -> str | None:
    """The header's value; one sent more than once is a list, which no exact value equals."""
    values = headers.getlist(name)
    return ",".join(values) if values else None


def _reply(status: int, line: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"detail": line}, status_code=status, headers=headers)


def _known_error(status: int, line: str | None, request: Request, error: Exception) -> JSONResponse:
    if status == 500:
        _log_failure(error)
    return _reply(status, str(error) if line is None else line)


def _invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
    """The first problem in one line: the field and the rule, never the value."""
    problem = error.errors()[0]
    if problem["type"] == "json_invalid":
        return _reply(422, "The request body is not valid JSON.")
    field = [part for part in problem["loc"] if isinstance(part, str)][-1]
    # The only value checked by code and not by a rule of its type is an upload.
    rule = "must be an uploaded file" if problem["type"] == "value_error" else problem["msg"]
    return _reply(422, f"Invalid {field}: {rule}.")


def _http_error(request: Request, error: HTTPException) -> JSONResponse:
    """FastAPI answers 400 for a body it cannot read; here 400 is only the tenant's, so that is 422."""
    if error.status_code == 400:
        return _reply(422, _UNREADABLE_BODY)
    return _reply(error.status_code, str(error.detail), error.headers)


def _log_failure(error: Exception) -> None:
    frame = traceback.extract_tb(error.__traceback__)[-1]
    log.error(
        "request failed: %s at %s:%s", type(error).__name__, PurePath(frame.filename).name, frame.lineno
    )
