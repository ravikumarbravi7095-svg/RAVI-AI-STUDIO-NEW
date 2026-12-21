import os
import secrets
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

APP_NAME = "RAVI AI STUDIO"
API_KEY = os.getenv("RAVI_API_KEY", "").strip()
OUTPUT_DIR = Path(os.getenv("RAVI_OUTPUT_DIR", "/kaggle/working/ravi_outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title=APP_NAME, version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

class ImageRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    aspect_ratio: str = "9:16"

class VideoRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    duration: int = Field(default=5, ge=5, le=120)
    aspect_ratio: str = "9:16"

def verify_api_key(value: Optional[str]):
    if not API_KEY:
        raise HTTPException(status_code=503, detail="Backend API key is not configured")
    if not value or not secrets.compare_digest(value, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key")

@app.get("/health")
def health():
    return {
        "project": APP_NAME,
        "status": "healthy",
        "api": "online",
        "image_engine": "not_connected",
        "video_engine": "not_connected"
    }

@app.post("/generate-image")
def generate_image(request: ImageRequest, x_api_key: Optional[str] = Header(default=None)):
    verify_api_key(x_api_key)
    raise HTTPException(status_code=503, detail="Image generation engine is not connected yet")

@app.post("/generate-video")
def generate_video(request: VideoRequest, x_api_key: Optional[str] = Header(default=None)):
    verify_api_key(x_api_key)
    raise HTTPException(status_code=503, detail="LTX video generation engine is not connected yet")

@app.get("/video-status/{job_id}")
def video_status(job_id: str, x_api_key: Optional[str] = Header(default=None)):
    verify_api_key(x_api_key)
    raise HTTPException(status_code=404, detail="Job not found")

@app.get("/video-download/{job_id}")
def video_download(job_id: str, x_api_key: Optional[str] = Header(default=None)):
    verify_api_key(x_api_key)
    raise HTTPException(status_code=404, detail="Video file not found")
