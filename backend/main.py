import os
import secrets
import sys
import uuid
import time
import multiprocessing as mp
from queue import Empty
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Literal
from threading import Lock

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.storyboard_models import (
    StoryboardCreate, Storyboard, Scene, SceneUpdate, SceneReorder, SceneSplit
)
from backend.storyboard_store import (
    save_storyboard, get_storyboard,
    list_storyboards, delete_storyboard, update_scene, reorder_scenes,
    sync_storyboard_status, split_scene
)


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

# Spawn-based isolated video worker process management
MP_CONTEXT = mp.get_context("spawn")
JOB_PROCESSES = {}
JOB_RESULT_QUEUES = {}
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



# ========== STORYBOARD API INTEGRATION ==========

@app.post("/storyboards")
def create_storyboard(
    request: StoryboardCreate,
    x_api_key: Optional[str] = Header(default=None)
):
    verify_api_key(x_api_key)

    scenes = [
        Scene(
            scene_number=index,
            prompt=item.prompt,
            duration=item.duration,
            aspect_ratio=item.aspect_ratio
        )
        for index, item in enumerate(request.scenes, start=1)
    ]

    storyboard = Storyboard(
        title=request.title,
        scenes=scenes
    )

    return save_storyboard(storyboard)


@app.get("/storyboards")
def get_all_storyboards(
    x_api_key: Optional[str] = Header(default=None)
):
    verify_api_key(x_api_key)
    return list_storyboards()


@app.get("/storyboards/{storyboard_id}")
def get_one_storyboard(
    storyboard_id: str,
    x_api_key: Optional[str] = Header(default=None)
):
    verify_api_key(x_api_key)

    storyboard = get_storyboard(storyboard_id)
    if storyboard is None:
        raise HTTPException(
            status_code=404,
            detail="Storyboard not found"
        )

    return storyboard


@app.delete("/storyboards/{storyboard_id}")
def remove_storyboard(
    storyboard_id: str,
    x_api_key: Optional[str] = Header(default=None)
):
    verify_api_key(x_api_key)

    deleted = delete_storyboard(storyboard_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Storyboard not found"
        )

    return {
        "status": "deleted",
        "storyboard_id": storyboard_id
    }

# ========== END STORYBOARD API INTEGRATION ==========




# ========== SCENE EDITING API INTEGRATION ==========

@app.patch("/storyboards/{storyboard_id}/scenes/{scene_id}")
def edit_storyboard_scene(
    storyboard_id: str,
    scene_id: str,
    request: SceneUpdate,
    x_api_key: Optional[str] = Header(default=None)
):
    verify_api_key(x_api_key)

    try:
        result = update_scene(
            storyboard_id,
            scene_id,
            request.model_dump(exclude_unset=True)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Storyboard or scene not found"
        )

    return result


@app.put("/storyboards/{storyboard_id}/scenes/reorder")
def reorder_storyboard_scenes(
    storyboard_id: str,
    request: SceneReorder,
    x_api_key: Optional[str] = Header(default=None)
):
    verify_api_key(x_api_key)

    try:
        result = reorder_scenes(
            storyboard_id,
            request.scene_ids
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Storyboard not found"
        )

    return result

# ========== END SCENE EDITING API INTEGRATION ==========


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



def start_video_worker(job_id: str, request: VideoRequest):
    """Start an isolated LTX video worker process."""
    from backend.video_worker import run_video_worker

    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job or job.get("status") != "queued":
            raise RuntimeError("Job is not available for worker startup")

        if job_id in JOB_PROCESSES:
            raise RuntimeError("Worker process already registered")

        result_queue = MP_CONTEXT.Queue()

        process = MP_CONTEXT.Process(
            target=run_video_worker,
            args=(
                job_id,
                request.prompt,
                request.duration,
                request.aspect_ratio,
                str(LTX_ROOT),
                str(LTX_CONFIG),
                str(OUTPUT_DIR / job_id),
                result_queue,
            ),
            name=f"RAVI-LTX-{job_id[:8]}",
            daemon=False,
        )

        job.update({
            "status": "processing",
            "started_at": utc_now(),
            "started_monotonic": time.monotonic(),
        })

        JOB_RESULT_QUEUES[job_id] = result_queue
        JOB_PROCESSES[job_id] = process

        try:
            process.start()
        except Exception:
            JOB_PROCESSES.pop(job_id, None)
            JOB_RESULT_QUEUES.pop(job_id, None)
            job.update({
                "status": "failed",
                "error": "Unable to start video worker process",
                "finished_at": utc_now(),
            })
            result_queue.close()
            raise

    return process.pid




def sync_storyboard_scene_job(job_id: str):
    """Synchronize a video job result with its storyboard scene."""

    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return False

        storyboard_id = job.get("storyboard_id")
        scene_id = job.get("scene_id")
        status = job.get("status")

        if not storyboard_id or not scene_id:
            return False

        updates = {"status": status}

        if status == "completed":
            updates["video_file"] = job.get("file")
        elif status in ("failed", "cancelled"):
            updates["error"] = job.get(
                "error",
                "Video generation cancelled" if status == "cancelled"
                else "Video generation failed"
            )

    updated_scene = update_scene(storyboard_id, scene_id, updates)

    if updated_scene is None:
        return False

    sync_storyboard_status(storyboard_id)
    return True


def collect_video_worker_result(job_id: str):
    """Collect worker results and clean up exited worker resources."""
    result_queue = JOB_RESULT_QUEUES.get(job_id)
    process = JOB_PROCESSES.get(job_id)

    if result_queue is None:
        if process is not None and not process.is_alive():
            cleanup_video_worker_resources(job_id)
        return False

    try:
        worker_result = result_queue.get_nowait()
    except Empty:
        worker_result = None
    except Exception:
        worker_result = None

    if worker_result is not None:
        with JOBS_LOCK:
            job = JOBS.get(job_id)

            if job and job.get("status") == "processing":
                if worker_result.get("status") == "completed":
                    output_file = Path(worker_result.get("file", ""))

                    try:
                        output_file.resolve().relative_to(
                            (OUTPUT_DIR / job_id).resolve()
                        )
                        valid_file = output_file.is_file()
                    except (ValueError, OSError):
                        valid_file = False

                    if valid_file:
                        job.update({
                            "status": "completed",
                            "file": str(output_file),
                            "finished_at": utc_now(),
                        })
                    else:
                        job.update({
                            "status": "failed",
                            "error": "Worker returned an invalid output file",
                            "finished_at": utc_now(),
                        })
                else:
                    job.update({
                        "status": "failed",
                        "error": str(worker_result.get("error", "Video worker failed"))[:1000],
                        "finished_at": utc_now(),
                    })

        # Synchronize completed or failed video job with its storyboard scene.
        sync_storyboard_scene_job(job_id)

        if process is not None:
            process.join(timeout=1)

            if not process.is_alive():
                cleanup_video_worker_resources(job_id)

        return True

    if process is not None and not process.is_alive():
        with JOBS_LOCK:
            job = JOBS.get(job_id)

            if job and job.get("status") == "processing":
                job.update({
                    "status": "failed",
                    "error": f"Video worker exited without a result (exit code: {process.exitcode})",
                    "finished_at": utc_now(),
                })

        sync_storyboard_scene_job(job_id)
        cleanup_video_worker_resources(job_id)
        return True

    return False


def cleanup_video_worker_resources(job_id: str):
    """Safely release an exited worker process and its result queue."""
    with JOBS_LOCK:
        process = JOB_PROCESSES.get(job_id)
        result_queue = JOB_RESULT_QUEUES.get(job_id)

        if process is not None and process.is_alive():
            return False

        JOB_PROCESSES.pop(job_id, None)
        JOB_RESULT_QUEUES.pop(job_id, None)

    try:
        if process is not None:
            process.join(timeout=0)
            process.close()
    except Exception:
        pass

    try:
        if result_queue is not None:
            # Avoid blocking shutdown if a worker was terminated abruptly.
            result_queue.cancel_join_thread()
            result_queue.close()
    except Exception:
        pass

    return True


def stop_video_worker(job_id: str, grace_seconds: float = 5.0):
    """Stop a worker and clean up its process and queue resources."""
    process = JOB_PROCESSES.get(job_id)

    if process is None:
        cleanup_video_worker_resources(job_id)
        return {
            "stopped": True,
            "reason": "No worker process registered",
        }

    try:
        if process.is_alive():
            process.terminate()
            process.join(timeout=grace_seconds)

        if process.is_alive():
            process.kill()
            process.join(timeout=grace_seconds)

        stopped = not process.is_alive()

        if stopped:
            cleanup_video_worker_resources(job_id)

        return {
            "stopped": stopped,
            "exitcode": process.exitcode if not stopped else None,
            "reason": "Process stopped" if stopped else "Process did not stop",
        }

    except Exception as exc:
        return {
            "stopped": False,
            "error": str(exc)[:500],
        }


def run_ltx_video_job(job_id: str, request: VideoRequest):
    with LTX_JOB_LOCK:
        _run_ltx_video_job(job_id, request)




@app.post("/storyboards/{storyboard_id}/scenes/{scene_id}/generate")
def generate_storyboard_scene(
    storyboard_id: str,
    scene_id: str,
    x_api_key: Optional[str] = Header(default=None)
):
    verify_api_key(x_api_key)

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
            detail="PyTorch is unavailable."
        )

    storyboard = get_storyboard(storyboard_id)

    if storyboard is None:
        raise HTTPException(status_code=404, detail="Storyboard not found")

    scenes = storyboard.get("scenes", [])

    scene = next(
        (item for item in scenes if item.get("scene_id") == scene_id),
        None
    )

    if scene is None:
        raise HTTPException(status_code=404, detail="Scene not found")

    if scene.get("status") in ("queued", "processing"):
        raise HTTPException(
            status_code=409,
            detail="Scene already has an active generation"
        )

    job_id = str(uuid.uuid4())

    request = VideoRequest(
        prompt=scene["prompt"],
        duration=scene["duration"],
        aspect_ratio=scene["aspect_ratio"]
    )

    with JOBS_LOCK:
        JOBS[job_id] = {
            "status": "queued",
            "created_at": utc_now(),
            "created_monotonic": time.monotonic(),
            "storyboard_id": storyboard_id,
            "scene_id": scene_id,
        }

    update_scene(
        storyboard_id,
        scene_id,
        {
            "status": "queued",
            "video_job_id": job_id,
            "video_file": None,
            "error": None,
        }
    )

    try:
        process_pid = start_video_worker(job_id, request)
        sync_storyboard_scene_job(job_id)
    except Exception as exc:
        with JOBS_LOCK:
            JOBS[job_id].update({
                "status": "failed",
                "error": str(exc)[:1000],
                "finished_at": utc_now(),
            })

        sync_storyboard_scene_job(job_id)

        raise HTTPException(
            status_code=503,
            detail=f"Unable to start scene video worker: {str(exc)[:300]}"
        )

    return {
        "storyboard_id": storyboard_id,
        "scene_id": scene_id,
        "job_id": job_id,
        "status": "processing",
        "worker_pid": process_pid,
        "message": "Scene video generation worker started"
    }


@app.post("/generate-video")
def generate_video(
    request: VideoRequest,
    x_api_key: Optional[str] = Header(default=None)
):
    verify_api_key(x_api_key)

    # Do not start video jobs when CUDA GPU is unavailable.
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

    job_id = str(uuid.uuid4())

    with JOBS_LOCK:
        JOBS[job_id] = {
            "status": "queued",
            "created_at": utc_now(),
            "created_monotonic": time.monotonic(),
        }

    try:
        process_pid = start_video_worker(job_id, request)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Unable to start video worker: {str(exc)[:300]}"
        )

    return {
        "job_id": job_id,
        "status": "processing",
        "worker_pid": process_pid,
        "message": "Video generation worker started"
    }



@app.get("/video-status/{job_id}")
def video_status(job_id: str, x_api_key: Optional[str] = Header(default=None)):
    verify_api_key(x_api_key)

    # Collect worker result before checking timeout.
    collect_video_worker_result(job_id)

    should_stop_worker = False
    should_sync_storyboard = False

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
                should_sync_storyboard = True

        elif job["status"] == "processing":
            elapsed = now - job.get("started_monotonic", now)
            if elapsed > PROCESSING_TIMEOUT_SECONDS:
                job.update({
                    "status": "failed",
                    "error": "Video generation processing timeout",
                    "finished_at": utc_now(),
                })
                should_stop_worker = True
                should_sync_storyboard = True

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

    # Synchronize storyboard and stop worker outside the job lock.
    if should_sync_storyboard:
        sync_storyboard_scene_job(job_id)

    if should_stop_worker:
        stop_video_worker(job_id)

    return result


@app.post("/video-cancel/{job_id}")
def cancel_video(
    job_id: str,
    x_api_key: Optional[str] = Header(default=None)
):
    verify_api_key(x_api_key)

    with JOBS_LOCK:
        job = JOBS.get(job_id)

        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        if job.get("status") in {"completed", "failed", "cancelled"}:
            return {
                "job_id": job_id,
                "status": job["status"],
                "message": "Job is already finished"
            }

        job.update({
            "status": "cancelled",
            "error": "Cancelled by user",
            "finished_at": utc_now(),
        })

    # Synchronize the storyboard scene before stopping the worker.
    sync_storyboard_scene_job(job_id)

    # Terminate the worker outside the job lock.
    stop_result = stop_video_worker(job_id)

    return {
        "job_id": job_id,
        "status": "cancelled",
        "worker_stopped": stop_result.get("stopped", False),
        "message": "Video generation cancellation requested"
    }


@app.get("/video-download/{job_id}")
def video_download(job_id: str, x_api_key: Optional[str] = Header(default=None)):
    verify_api_key(x_api_key)

    with JOBS_LOCK:
        job = JOBS.get(job_id)

        if not job or job.get("status") != "completed":
            raise HTTPException(
                status_code=404,
                detail="Completed video not found"
            )

        output_file = Path(job["file"])

        try:
            output_file.resolve().relative_to(
                (OUTPUT_DIR / job_id).resolve()
            )
        except (ValueError, OSError):
            raise HTTPException(
                status_code=403,
                detail="Invalid video output path"
            )

        if not output_file.is_file():
            raise HTTPException(
                status_code=404,
                detail="Video file not found"
            )

    return FileResponse(
        output_file,
        media_type="video/mp4",
        filename=f"RAVI_AI_{job_id}.mp4"
    )


@app.post("/storyboards/{storyboard_id}/scenes/{scene_id}/split")
def split_storyboard_scene(
    storyboard_id: str,
    scene_id: str,
    request: SceneSplit,
    x_api_key: Optional[str] = Header(default=None)
):
    verify_api_key(x_api_key)

    try:
        result = split_scene(storyboard_id, scene_id, request.split_at)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if result is None:
        raise HTTPException(status_code=404, detail="Storyboard or scene not found")

    return {
        "message": "Scene split successfully",
        "first_scene": result["first_scene"],
        "second_scene": result["second_scene"],
        "storyboard": result["storyboard"]
    }
