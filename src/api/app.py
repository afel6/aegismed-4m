"""The FastAPI gateway: the tenant check, the errors and the endpoints of docs/contracts/api.md."""

import logging
import traceback
from functools import partial
from pathlib import PurePath
from typing import Annotated, Any, get_args

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.core.errors import (
    AegisError,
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
from src.core.schemas import Mode, TenantContext
from src.core.settings import settings_or_exit
from src.core.tenancy import check_patient_ids, tenant_context

log = logging.getLogger(__name__)

HEALTH_PATH = "/api/health"
MAX_QUESTION_CHARS = 2000

# The status of each error and its line; None takes the error's own line, which src/core words.
_ERRORS: dict[type[AegisError], tuple[int, str | None]] = {
    TenantError: (400, "X-Tenant-ID must be exactly Clinic_A or Clinic_B."),
    CrossTenantAccessError: (403, "The request names a patient of another clinic."),
    UnsafeSQLError: (422, None),
    VisionParseError: (422, "The lab report could not be read."),
    LLMUnavailableError: (503, None),
}
_UNEXPECTED = "Something went wrong. Please try again."
_UNREADABLE_BODY = "The request body could not be read."


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    # Left out it is None; pydantic does not validate a default, so a null in the body is refused.
    patient_id: str = Field(default=None)


class Gateway:
    """Runs before any body is read: the tenant check of every path but health, and the reply to an error that
    nothing below handled. Such an error is logged by its kind and place only: its text can hold data."""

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
            log.error("request failed: %s at %s", type(error).__name__, _place(error))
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
    app.state.llm = RedactingLLM(llm or router, Redactor(partial(patient_names, settings.POSTGRES_URL)))
    app.add_middleware(Gateway, mode=settings.MODE)
    for kind, (status, line) in _ERRORS.items():
        app.add_exception_handler(kind, partial(_known_error, status, line))
    app.add_exception_handler(RequestValidationError, _invalid_request)
    app.add_exception_handler(HTTPException, _http_error)

    @app.get(HEALTH_PATH)
    def health() -> dict[str, Any]:
        loaded = llm is not None or router.ready(settings.MODE)
        return {"status": "ok", "mode": settings.MODE, "models_loaded": loaded}

    @app.post("/api/query")
    def query(body: QueryRequest, ctx: Annotated[TenantContext, Depends(_query_context)]) -> None:
        check_patient_ids(ctx, body.question, body.patient_id or "")
        raise LLMUnavailableError("The assistant is not ready yet.")

    return app


def _query_context(request: Request) -> TenantContext:
    """The request's context with the mode of X-Mode, when it is sent."""
    ctx: TenantContext = request.state.ctx
    mode = _header(request.headers, "x-mode")
    if mode is None:
        return ctx
    if mode not in get_args(Mode):
        line = "must be " + " or ".join(get_args(Mode))
        raise RequestValidationError([{"type": "literal_error", "loc": ("header", "X-Mode"), "msg": line}])
    return ctx.model_copy(update={"mode": mode})


def _header(headers: Headers, name: str) -> str | None:
    """The header's value; one sent more than once is a list, which no exact value equals."""
    values = headers.getlist(name)
    return ",".join(values) if values else None


def _reply(status: int, line: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"detail": line}, status_code=status, headers=headers)


def _known_error(status: int, line: str | None, request: Request, error: AegisError) -> JSONResponse:
    return _reply(status, str(error) if line is None else line)


def _invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
    """The first problem in one line: the field and the rule, never the value."""
    problem = error.errors()[0]
    if problem["type"] == "json_invalid":
        return _reply(422, "The request body is not valid JSON.")
    field = [part for part in problem["loc"] if isinstance(part, str)][-1]
    return _reply(422, f"Invalid {field}: {problem['msg']}.")


def _http_error(request: Request, error: HTTPException) -> JSONResponse:
    """FastAPI answers 400 for a body it cannot read; here 400 is only the tenant's, so that is 422."""
    if error.status_code == 400:
        return _reply(422, _UNREADABLE_BODY)
    return _reply(error.status_code, str(error.detail), error.headers)


def _place(error: Exception) -> str:
    frame = traceback.extract_tb(error.__traceback__)[-1]
    return f"{PurePath(frame.filename).name}:{frame.lineno}"
