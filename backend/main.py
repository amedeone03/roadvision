from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel, Field

from backend.uploads import save_uploaded_video

app = FastAPI(title="RoadVision API", version="0.1.0")


class VideoUploadResponse(BaseModel):
    video_id: str
    filename: str
    size_bytes: int = Field(ge=0)
    status: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/videos", response_model=VideoUploadResponse, status_code=201)
async def upload_video(file: UploadFile = File(...)):
    return await save_uploaded_video(file)
