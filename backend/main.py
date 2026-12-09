from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel, Field

from backend.jobs import create_job, ensure_database, fetch_job, public_job_view
from backend.uploads import save_uploaded_video


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_database()
    yield


app = FastAPI(title="RoadVision API", version="0.1.0", lifespan=lifespan)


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


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/videos", response_model=VideoUploadResponse, status_code=201)
async def upload_video(file: UploadFile = File(...)):
    return await save_uploaded_video(file)


@app.post("/api/jobs", response_model=JobCreateResponse, status_code=202)
def create_processing_job(body: JobCreateRequest):
    job = create_job(body.video_id)
    view = public_job_view(job)
    return {
        "job_id": view["job_id"],
        "video_id": view["video_id"],
        "status": view["status"],
        "created_at": view["created_at"],
    }


@app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
def get_processing_job(job_id: str):
    return public_job_view(fetch_job(job_id))
