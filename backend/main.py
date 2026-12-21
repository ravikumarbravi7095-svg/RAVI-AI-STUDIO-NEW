import os
import secrets
import sys
import uuid
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Literal
from threading import Lock

from fastapi import FastAPI, Header, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

APP_NAME = "RAVI AI STUDIO"
API_KEY = os.getenv("RAVI_API_KEY", "").strip()
OUTPUT_DIR = Path(os.getenv("RAVI_OUTPUT_DIR", "/kaggle/working/ravi_outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LTX_ROOT = Path(os.getenv(
    "LTX_VIDEO_ROOT", "/kaggle/working/RAVI-LTX-Video"
))
LTX_CONFIG = LTX_ROOT / "configs/ravi-kaggle-t4-fp16.yaml"
JOBS = {}
LTX_JOB_LOCK = Lock()
JOBS_LOCK = Lock()
QUEUE_TIMEOUT_SECONDS = 120
PROCESSING_TIMEOUT_SECONDS = 1200

app = FastAPI(title=APP_NAME, version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

class ImageRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5"] = "9:16"

class VideoRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    duration: int = Field(default=5, ge=5, le=10)
    aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5"] = "9:16"

def utc_now():
    return datetime.now(timezone.utc).isoformat()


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
        "video_engine": "configured" if LTX_ROOT.is_dir() and LTX_CONFIG.is_file() else "unavailable"
    }

@app.post("/generate-image")
def generate_image(request: ImageRequest, x_api_key: Optional[str] = Header(default=None)):
    verify_api_key(x_api_key)
    raise HTTPException(status_code=503, detail="Image generation engine is not connected yet")


def update_job_if_status(job_id: str, expected_status: str, updates: dict):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job or job.get("status") != expected_status:
            return False
        job.update(updates)
        return True


def _run_ltx_video_job(job_id: str, request: VideoRequest):
    started = update_job_if_status(job_id, "queued", {
        "status": "processing",
        "started_at": utc_now(),
        "started_monotonic": time.monotonic(),
    })
    if not started:
        return

    try:
        if not LTX_ROOT.is_dir() or not LTX_CONFIG.is_file():
            raise RuntimeError("LTX engine or configuration not found")

        sys.path.insert(0, str(LTX_ROOT))
        from ltx_video.inference import InferenceConfig, infer

        dimensions = {
            "9:16": (512, 288),
            "16:9": (288, 512),
            "1:1": (512, 512),
            "4:5": (640, 512),
        }

        height, width = dimensions[request.aspect_ratio]
        job_dir = OUTPUT_DIR / job_id

        config = InferenceConfig(
            prompt=request.prompt,
            output_path=str(job_dir),
            pipeline_config=str(LTX_CONFIG),
            height=height,
            width=width,
            num_frames=request.duration * 8 + 1,
            frame_rate=8,
            offload_to_cpu=False,
        )

        generated_files = infer(config)

        if not generated_files:
            raise RuntimeError("LTX returned no output files")

        output_file = Path(generated_files[0]).resolve()
        output_file.relative_to(job_dir.resolve())

        if not output_file.is_file():
            raise RuntimeError("Generated video file not found")

        update_job_if_status(job_id, "processing", {
            "status": "completed",
            "file": str(output_file),
            "finished_at": utc_now(),
        })

    except Exception as exc:
        update_job_if_status(job_id, "processing", {
            "status": "failed",
            "error": str(exc)[:1000],
            "finished_at": utc_now(),
        })


def run_ltx_video_job(job_id: str, request: VideoRequest):
    with LTX_JOB_LOCK:
        _run_ltx_video_job(job_id, request)


@app.post("/generate-video")
def generate_video(
    request: VideoRequest,
    background_tasks: BackgroundTasks,
    x_api_key: Optional[str] = Header(default=None)
):
    verify_api_key(x_api_key)

    # Do not queue video jobs when CUDA GPU is unavailable.
    try:
        import torch
        if not torch.cuda.is_available():
            raise HTTPException(
                status_code=503,
                detail="Video generation is temporarily unavailable: GPU is not available."
            )
    except ImportError:
        raise HTTPException(
            status_code=503,
            detail="Video generation is temporarily unavailable: PyTorch is unavailable."
        )

    if request.aspect_ratio not in {"9:16", "16:9", "1:1", "4:5"}:
        raise HTTPException(status_code=422, detail="Unsupported aspect ratio")

    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "status": "queued",
        "created_at": utc_now(),
        "created_monotonic": time.monotonic(),
    }

    background_tasks.add_task(run_ltx_video_job, job_id, request)

    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Video generation job accepted"
    }



@app.get("/video-status/{job_id}")
def video_status(job_id: str, x_api_key: Optional[str] = Header(default=None)):
    verify_api_key(x_api_key)

    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        now = time.monotonic()

        if job["status"] == "queued":
            elapsed = now - job.get("created_monotonic", now)
            if elapsed > QUEUE_TIMEOUT_SECONDS:
                job.update({
                    "status": "failed",
                    "error": "Job queue timeout",
                    "finished_at": utc_now(),
                })

        elif job["status"] == "processing":
            elapsed = now - job.get("started_monotonic", now)
            if elapsed > PROCESSING_TIMEOUT_SECONDS:
                job.update({
                    "status": "failed",
                    "error": "Video generation processing timeout",
                    "finished_at": utc_now(),
                })

        result = {
            "job_id": job_id,
            "status": job["status"],
            "created_at": job.get("created_at"),
        }

        if job.get("started_at"):
            result["started_at"] = job["started_at"]

        if job.get("finished_at"):
            result["finished_at"] = job["finished_at"]

        if job["status"] == "completed":
            result["download_url"] = f"/video-download/{job_id}"
        elif job["status"] == "failed":
            result["error"] = job.get("error", "Generation failed")

    return result


@app.get("/video-download/{job_id}")
def video_download(job_id: str, x_api_key: Optional[str] = Header(default=None)):
    verify_api_key(x_api_key)

    job = JOBS.get(job_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed video not found")

    output_file = Path(job["file"])
    if not output_file.is_file():
        raise HTTPException(status_code=404, detail="Video file not found")

    return FileResponse(
        output_file,
        media_type="video/mp4",
        filename=f"RAVI_AI_{job_id}.mp4"
    )
