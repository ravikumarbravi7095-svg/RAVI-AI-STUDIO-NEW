
from typing import Literal
from pydantic import BaseModel, Field
from uuid import uuid4


class SceneCreate(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    duration: int = Field(default=5, ge=5, le=10)
    aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5"] = "9:16"


class Scene(BaseModel):
    scene_id: str = Field(default_factory=lambda: str(uuid4()))
    scene_number: int = Field(ge=1)
    prompt: str
    duration: int
    aspect_ratio: str
    status: Literal["draft", "queued", "processing", "completed", "failed", "cancelled"] = "draft"
    video_job_id: str | None = None
    video_file: str | None = None
    error: str | None = None


class StoryboardCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    scenes: list[SceneCreate] = Field(min_length=1, max_length=100)


class Storyboard(BaseModel):
    storyboard_id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    scenes: list[Scene] = Field(default_factory=list)
    status: Literal["draft", "processing", "completed", "failed"] = "draft"



class SceneUpdate(BaseModel):
    prompt: str | None = Field(default=None, min_length=3, max_length=4000)
    duration: int | None = Field(default=None, ge=5, le=10)
    aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5"] | None = None


class SceneReorder(BaseModel):
    scene_ids: list[str] = Field(min_length=1, max_length=100)


class SceneSplit(BaseModel):
    split_at: int = Field(gt=0)
