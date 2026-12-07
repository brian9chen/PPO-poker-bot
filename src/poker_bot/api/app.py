# Generated with OpenAI Codex; see ATTRIBUTION.md.
from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
import torch

from poker_bot.agents import load_policy

from .sessions import SessionError, SessionStore
from .limits import TokenBucket
from .settings import Settings
from .views import SessionView

logger = logging.getLogger("poker_bot.api")
WEB_ROOT = Path(__file__).resolve().parents[2] / "web"


class RevisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    expected_revision: Annotated[int, Field(ge=0)]


class ActionRequest(RevisionRequest):
    action_id: Annotated[int, Field(ge=0, le=8)]


@dataclass(frozen=True)
class HealthView:
    status: Literal["ready"]
    model_sha256: str
    device: Literal["cpu"]
    torch_threads: int


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        torch.set_num_threads(settings.torch_threads)
        policy = load_policy(settings.model_path, device="cpu", deterministic=False)
        if settings.model_sha256 is not None and policy.checkpoint["sha256"] != settings.model_sha256:
            raise ValueError("checkpoint SHA-256 does not match POKER_MODEL_SHA256")
        app.state.sessions = SessionStore(
            policy, ttl_seconds=settings.session_ttl_seconds, max_sessions=settings.max_sessions,
            mutation_rate=(settings.mutation_per_minute, settings.mutation_burst),
        )
        app.state.create_limit = TokenBucket(settings.create_per_minute, settings.create_burst)
        app.state.health = HealthView("ready", policy.checkpoint["sha256"], "cpu", settings.torch_threads)
        logger.info("model_ready sha256=%s device=cpu torch_threads=%d", policy.checkpoint["sha256"], settings.torch_threads)
        try:
            yield
        finally:
            app.state.sessions.clear()
            app.state.sessions = None
            app.state.health = None

    app = FastAPI(
        title="Heads-up Poker API", version="1.0", lifespan=lifespan,
        responses={status: {"model": ErrorResponse} for status in (404, 409, 422, 429, 503)},
    )
    app.state.sessions = None
    app.state.health = None

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        start = perf_counter()
        try:
            response = await call_next(request)
        except Exception as error:
            logger.error("request_failed exception_type=%s", type(error).__name__)
            response = _error(503, "service_unavailable", "Service unavailable; try again later.")
        route = request.scope.get("route")
        logger.info(
            "request method=%s route=%s status=%d duration_ms=%.3f",
            request.method, getattr(route, "path", "<unmatched>"), response.status_code,
            (perf_counter() - start) * 1000,
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(SessionError)
    async def session_error(request: Request, error: SessionError):
        response = _error(error.status_code, error.code, str(error))
        if error.retry_after is not None:
            response.headers["Retry-After"] = str(error.retry_after)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        # Validation details can echo submitted private data or capability URLs.
        return _error(422, "invalid_request", "Invalid request body or parameters.")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_ROOT / "index.html")

    @app.get("/healthz", response_model=HealthView)
    def health(request: Request):
        if request.app.state.health is None:
            raise SessionError(503, "service_unavailable", "Service is not ready.")
        return request.app.state.health

    @app.post("/sessions", response_model=SessionView, status_code=201)
    def create_session(request: Request):
        retry = request.app.state.create_limit.retry_after()
        if retry:
            raise SessionError(429, "rate_limited", "Too many new games; wait before trying again.", retry_after=retry)
        return request.app.state.sessions.create()

    @app.get("/sessions/{session_id}", response_model=SessionView)
    def get_session(session_id: str, request: Request):
        return request.app.state.sessions.get(session_id)

    @app.post("/sessions/{session_id}/actions", response_model=SessionView)
    def act(session_id: str, body: ActionRequest, request: Request):
        return request.app.state.sessions.act(session_id, body.action_id, body.expected_revision)

    @app.post("/sessions/{session_id}/hands", response_model=SessionView)
    def new_hand(session_id: str, body: RevisionRequest, request: Request):
        return request.app.state.sessions.new_hand(session_id, body.expected_revision)

    @app.delete("/sessions/{session_id}", status_code=204)
    def delete_session(session_id: str, request: Request):
        request.app.state.sessions.delete(session_id)
        return Response(status_code=204)

    app.mount("/static", StaticFiles(directory=WEB_ROOT, check_dir=False), name="static")
    return app
