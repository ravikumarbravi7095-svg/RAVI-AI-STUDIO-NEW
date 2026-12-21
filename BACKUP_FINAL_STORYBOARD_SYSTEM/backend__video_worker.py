
import os
import sys
import traceback
from pathlib import Path


def run_video_worker(
    job_id,
    prompt,
    duration,
    aspect_ratio,
    ltx_root,
    ltx_config,
    output_dir,
    result_queue
):
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("GPU is not available in video worker")

        ltx_root = Path(ltx_root)
        ltx_config = Path(ltx_config)
        output_dir = Path(output_dir)

        if not ltx_root.is_dir():
            raise RuntimeError("LTX source directory not found")

        if not ltx_config.is_file():
            raise RuntimeError("LTX configuration not found")

        sys.path.insert(0, str(ltx_root))

        from ltx_video.inference import InferenceConfig, infer

        dimensions = {
            "9:16": (512, 288),
            "16:9": (288, 512),
            "1:1": (512, 512),
            "4:5": (640, 512),
        }

        if aspect_ratio not in dimensions:
            raise RuntimeError("Unsupported aspect ratio")

        height, width = dimensions[aspect_ratio]

        job_dir = output_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        config = InferenceConfig(
            prompt=prompt,
            output_path=str(job_dir),
            pipeline_config=str(ltx_config),
            height=height,
            width=width,
            num_frames=duration * 8 + 1,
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

        result_queue.put({
            "status": "completed",
            "file": str(output_file),
        })

    except BaseException as exc:
        result_queue.put({
            "status": "failed",
            "error": str(exc)[:1000],
            "traceback": traceback.format_exc()[-3000:],
        })
