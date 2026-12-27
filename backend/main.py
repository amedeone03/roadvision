from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend import settings
from backend.artifacts import artifact_response, build_job_events, build_job_summary
from backend.auth import (
    AuthConfigurationError,
    RequireSession,
    authenticate_admin,
    clear_session_cookie,
    create_session,
    destroy_session,
    purge_expired_sessions,
    read_session_id,
    set_session_cookie,
    validate_auth_configuration,
)
from backend.csrf import (
    current_csrf_token,
    issue_csrf_token,
    require_csrf,
    session_csrf_token,
    set_csrf_cookie,
)
from backend.jobs import (
    create_job,
    ensure_database,
    fetch_job,
    fetch_recent_jobs,
    public_job_view,
    repackage_job,
)
from backend.limits import (
    clear_login_failures,
    enforce_login_rate_limit,
    record_login_failure,
)
from backend.logging_config import configure_logging, get_logger
from backend.security_headers import SecurityHeadersMiddleware
from backend.uploads import receive_upload

logger = get_logger("roadvision.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_logging()
    validate_auth_configuration()
    ensure_database()
    purge_expired_sessions()
    logger.info("api ready docs=%s secure_cookies=%s", settings.ENABLE_DOCS, settings.SECURE_COOKIES)
    yield


_docs_url = "/docs" if settings.ENABLE_DOCS else None
_redoc_url = "/redoc" if settings.ENABLE_DOCS else None
_openapi_url = "/openapi.json" if settings.ENABLE_DOCS else None

app = FastAPI(
    title="RoadVision API",
    version="2.1.0",
    lifespan=lifespan,
    docs_url=_docs_url,
    redoc_url=_redoc_url,
    openapi_url=_openapi_url,
)
app.add_middleware(SecurityHeadersMiddleware)
if settings.TRUSTED_HOSTS:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.TRUSTED_HOSTS))


class VideoUploadResponse(BaseModel):
    video_id: str
    filename: str
    size_bytes: int = Field(ge=0)
    status: str


class JobCreateRequest(BaseModel):
    video_id: str


class JobCreateResponse(BaseModel):
    job_id: str
    video_id: str
    status: str
    created_at: str


class JobStatusResponse(BaseModel):
    job_id: str
    video_id: str
    status: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    artifacts: list[str] = Field(default_factory=list)
    playback_available: bool = False
    filename: str | None = None
    # True when the analysis files can be downloaded, even if packaging failed.
    results_available: bool = False
    can_repackage: bool = False


class JobListResponse(BaseModel):
    jobs: list[JobStatusResponse]
    total: int


class JobSummaryResponse(BaseModel):
    job_id: str
    frames_processed: int | None = None
    observation_count: int | None = None
    episode_count: int | None = None
    accepted_lane_frames: int | None = None
    elapsed_seconds: float | None = None
    processing_fps: float | None = None
    video_width: int | None = None
    video_height: int | None = None
    video_fps: float | None = None
    model_name: str | None = None
    device: str | None = None
    backend: str | None = None
    playback_available: bool = False


class ApproachEvidenceEpisode(BaseModel):
    """Image-space evidence for one tracked vehicle, not a collision warning."""

    track_id: int
    vehicle_type: str | None = None
    start_frame: int
    end_frame: int
    start_seconds: float
    end_seconds: float


class JobEventsResponse(BaseModel):
    job_id: str
    video_duration_seconds: float | None = None
    events: list[ApproachEvidenceEpisode]


class LoginRequest(BaseModel):
    username: str
    password: str


class SessionResponse(BaseModel):
    authenticated: bool
    username: str | None = None
    csrf_token: str


class MessageResponse(BaseModel):
    detail: str


@app.exception_handler(AuthConfigurationError)
async def auth_config_exception_handler(_request: Request, exc: AuthConfigurationError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/auth/csrf", response_model=SessionResponse)
def get_csrf_token(request: Request, response: Response):
    token = current_csrf_token(request)
    set_csrf_cookie(response, token)
    return SessionResponse(authenticated=False, username=None, csrf_token=token)


@app.get("/api/auth/session", response_model=SessionResponse)
def get_session(request: Request, response: Response):
    token = current_csrf_token(request)
    set_csrf_cookie(response, token)
    session_id = read_session_id(request)
    if session_id is None:
        return SessionResponse(authenticated=False, username=None, csrf_token=token)
    return SessionResponse(
        authenticated=True,
        username=settings.ADMIN_USERNAME,
        csrf_token=token,
    )


@app.post("/api/auth/login", response_model=SessionResponse)
def login(body: LoginRequest, request: Request, response: Response):
    require_csrf(request)
    enforce_login_rate_limit(request)

    # Uniform failure message avoids username enumeration.
    invalid = HTTPException(status_code=401, detail="invalid credentials")
    if not authenticate_admin(body.username, body.password):
        record_login_failure(request)
        raise invalid

    clear_login_failures(request)
    session_id = create_session()
    set_session_cookie(response, session_id)
    token = session_csrf_token(session_id)
    set_csrf_cookie(response, token)
    logger.info("login succeeded")
    return SessionResponse(
        authenticated=True,
        username=settings.ADMIN_USERNAME,
        csrf_token=token,
    )


@app.post("/api/auth/logout", response_model=MessageResponse)
def logout(request: Request, response: Response):
    require_csrf(request)
    destroy_session(read_session_id(request))
    clear_session_cookie(response)
    token = issue_csrf_token()
    set_csrf_cookie(response, token)
    return MessageResponse(detail="logged out")


_UPLOAD_REQUEST_BODY = {
    "required": True,
    "content": {
        "multipart/form-data": {
            "schema": {
                "type": "object",
                "required": ["file"],
                "properties": {"file": {"type": "string", "format": "binary"}},
            }
        }
    },
}


@app.post(
    "/api/videos",
    response_model=VideoUploadResponse,
    status_code=201,
    openapi_extra={"requestBody": _UPLOAD_REQUEST_BODY},
)
async def upload_video(request: Request, _session: RequireSession):
    require_csrf(request)
    return await receive_upload(request)


@app.post("/api/jobs", response_model=JobCreateResponse, status_code=202)
def create_processing_job(
    body: JobCreateRequest,
    request: Request,
    _session: RequireSession,
):
    require_csrf(request)
    job = create_job(body.video_id)
    view = public_job_view(job)
    return {
        "job_id": view["job_id"],
        "video_id": view["video_id"],
        "status": view["status"],
        "created_at": view["created_at"],
    }


@app.get("/api/jobs", response_model=JobListResponse)
def list_processing_jobs(_session: RequireSession, limit: int = Query(50, ge=1, le=100)):
    jobs, total = fetch_recent_jobs(limit)
    return {"jobs": [public_job_view(job) for job in jobs], "total": total}


@app.post("/api/jobs/{job_id}/repackage", response_model=JobStatusResponse, status_code=202)
def repackage_processing_job(job_id: str, request: Request, _session: RequireSession):
    require_csrf(request)
    return public_job_view(repackage_job(job_id))


@app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
def get_processing_job(job_id: str, _session: RequireSession):
    return public_job_view(fetch_job(job_id))


@app.get("/api/jobs/{job_id}/summary", response_model=JobSummaryResponse)
def get_job_summary(job_id: str, _session: RequireSession):
    return build_job_summary(job_id)


@app.get("/api/jobs/{job_id}/events", response_model=JobEventsResponse)
def get_job_events(job_id: str, _session: RequireSession):
    return build_job_events(job_id)


@app.get("/api/jobs/{job_id}/artifacts/{artifact_name}")
def get_job_artifact(
    job_id: str,
    artifact_name: str,
    _session: RequireSession,
    download: bool = Query(False, description="Force a Content-Disposition attachment download"),
) -> FileResponse:
    return artifact_response(job_id, artifact_name, download=download)
