
from typing import Literal
from pydantic import BaseModel, model_validator, Field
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
    trim_start: float = Field(default=0.0, ge=0.0)
    trim_end: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def validate_trim_range(self):
        effective_end = self.trim_end if self.trim_end is not None else self.duration
        if self.trim_start >= effective_end:
            raise ValueError("trim_start must be less than trim_end")
        if effective_end > self.duration:
            raise ValueError("trim_end cannot exceed duration")
        return self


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
    trim_start: float | None = Field(default=None, ge=0.0)
    trim_end: float | None = Field(default=None, ge=0.0)


class SceneReorder(BaseModel):
    scene_ids: list[str] = Field(min_length=1, max_length=100)


class SceneSplit(BaseModel):
    split_at: int = Field(gt=0)
