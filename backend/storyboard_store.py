
import json
import os
import threading
from pathlib import Path

STORAGE_DIR = Path(__file__).resolve().parent.parent / "data"
STORAGE_FILE = STORAGE_DIR / "storyboards.json"

STORE_LOCK = threading.RLock()


def _read_all():
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    if not STORAGE_FILE.exists():
        return {}

    with STORAGE_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Invalid storyboard storage format")

    return data


def _write_all(data):
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    temp_file = STORAGE_FILE.with_suffix(".tmp")

    with temp_file.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.flush()
        os.fsync(file.fileno())

    os.replace(temp_file, STORAGE_FILE)


def save_storyboard(storyboard):
    data = storyboard.model_dump(mode="json")

    with STORE_LOCK:
        scenes = data.get("scenes", [])
        statuses = [scene.get("status", "draft") for scene in scenes]

        if any(s in ("failed", "cancelled") for s in statuses):
            data["status"] = "failed"
        elif statuses and all(s == "completed" for s in statuses):
            data["status"] = "completed"
        elif any(s in ("queued", "processing") for s in statuses):
            data["status"] = "processing"
        else:
            data["status"] = "draft"

        all_data = _read_all()
        all_data[data["storyboard_id"]] = data
        _write_all(all_data)

    return data


def get_storyboard(storyboard_id):
    with STORE_LOCK:
        return _read_all().get(storyboard_id)


def list_storyboards():
    with STORE_LOCK:
        return list(_read_all().values())


def delete_storyboard(storyboard_id):
    with STORE_LOCK:
        all_data = _read_all()

        if storyboard_id not in all_data:
            return False

        del all_data[storyboard_id]
        _write_all(all_data)

    return True



def update_scene(storyboard_id, scene_id, updates):
    with STORE_LOCK:
        all_data = _read_all()
        storyboard = all_data.get(storyboard_id)

        if storyboard is None:
            return None

        for scene in storyboard.get("scenes", []):
            if scene.get("scene_id") == scene_id:
                new_duration = updates.get("duration", scene.get("duration", 5))
                new_start = updates.get("trim_start", scene.get("trim_start", 0.0))
                new_end = updates.get("trim_end", scene.get("trim_end"))

                effective_end = new_end if new_end is not None else new_duration

                if new_start < 0 or new_start >= effective_end:
                    raise ValueError("trim_start must be less than trim_end")

                if effective_end > new_duration:
                    raise ValueError("trim_end cannot exceed duration")

                for key, value in updates.items():
                    if value is not None:
                        scene[key] = value

                statuses = [
                    item.get("status", "draft")
                    for item in storyboard.get("scenes", [])
                ]

                if any(s in ("failed", "cancelled") for s in statuses):
                    storyboard["status"] = "failed"
                elif statuses and all(s == "completed" for s in statuses):
                    storyboard["status"] = "completed"
                elif any(s in ("queued", "processing") for s in statuses):
                    storyboard["status"] = "processing"
                else:
                    storyboard["status"] = "draft"

                _write_all(all_data)
                return scene

        return None

def reorder_scenes(storyboard_id, scene_ids):
    with STORE_LOCK:
        all_data = _read_all()
        storyboard = all_data.get(storyboard_id)

        if storyboard is None:
            return None

        scenes = storyboard.get("scenes", [])
        existing_ids = [scene["scene_id"] for scene in scenes]

        if len(scene_ids) != len(existing_ids):
            raise ValueError("All scene IDs must be provided exactly once")

        if len(set(scene_ids)) != len(scene_ids):
            raise ValueError("Duplicate scene IDs are not allowed")

        if set(scene_ids) != set(existing_ids):
            raise ValueError("Invalid scene IDs")

        scene_map = {scene["scene_id"]: scene for scene in scenes}

        storyboard["scenes"] = [
            scene_map[scene_id] for scene_id in scene_ids
        ]

        for index, scene in enumerate(storyboard["scenes"], start=1):
            scene["scene_number"] = index

        _write_all(all_data)
        return storyboard


def sync_storyboard_status(storyboard_id):
    """Recalculate and persist storyboard status from its scene statuses."""
    with STORE_LOCK:
        all_data = _read_all()
        storyboard = all_data.get(storyboard_id)

        if storyboard is None:
            return None

        scenes = storyboard.get("scenes", [])
        statuses = [scene.get("status", "draft") for scene in scenes]

        if any(status in ("failed", "cancelled") for status in statuses):
            status = "failed"
        elif statuses and all(item == "completed" for item in statuses):
            status = "completed"
        elif any(status in ("queued", "processing") for status in statuses):
            status = "processing"
        else:
            status = "draft"

        storyboard["status"] = status
        _write_all(all_data)
        return status


def split_scene(storyboard_id, scene_id, split_at):
    from uuid import uuid4

    with STORE_LOCK:
        all_data = _read_all()
        storyboard = all_data.get(storyboard_id)

        if storyboard is None:
            return None

        scenes = storyboard.get("scenes", [])

        for index, scene in enumerate(scenes):
            if scene.get("scene_id") != scene_id:
                continue

            duration = scene.get("duration", 5)
            trim_start = scene.get("trim_start", 0.0)
            trim_end = scene.get("trim_end")
            effective_end = trim_end if trim_end is not None else duration
            effective_duration = effective_end - trim_start

            if not isinstance(split_at, int):
                raise ValueError("Split position must be a whole number")

            if effective_duration != int(effective_duration):
                raise ValueError("Scene duration must be a whole number")

            if split_at < 5 or split_at > effective_duration - 5:
                raise ValueError("Both split scenes must be at least 5 seconds")

            first_duration = split_at
            second_duration = int(effective_duration - split_at)

            first_scene = dict(scene)
            second_scene = dict(scene)

            for item, number, part_duration in (
                (first_scene, index + 1, first_duration),
                (second_scene, index + 2, second_duration),
            ):
                item["scene_id"] = str(uuid4())
                item["scene_number"] = number
                item["duration"] = part_duration
                item["trim_start"] = 0.0
                item["trim_end"] = None
                item["status"] = "draft"
                item["video_job_id"] = None
                item["video_file"] = None
                item["error"] = None

            scenes[index:index + 1] = [first_scene, second_scene]

            for number, item in enumerate(scenes, start=1):
                item["scene_number"] = number

            _write_all(all_data)

            return {
                "first_scene": first_scene,
                "second_scene": second_scene,
                "storyboard": storyboard,
            }

        return None
