"""Request/response models."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class StudentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    roll_no: str | None = Field(default=None, max_length=40)
    email: str | None = Field(default=None, max_length=120)
    consented_at: str | None = None  # ISO date the consent form was signed


class StudentOut(BaseModel):
    id: int
    name: str
    roll_no: str | None
    email: str | None
    active: bool
    templates: int = 0


class ClassCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    code: str = Field(min_length=1, max_length=20)


class ClassOut(BaseModel):
    id: int
    name: str
    code: str
    students: int = 0


class EnrollStudents(BaseModel):
    student_ids: list[int] = Field(min_length=1)


class FaceResult(BaseModel):
    bbox: list[int]
    detection_confidence: float
    liveness_live: bool
    liveness_texture: float | None
    liveness_cnn: float | None
    decision: Literal["match", "unknown", "ambiguous", "spoof"]
    student_id: int | None
    student_name: str | None
    best_score: float
    margin: float


class FaceBox(BaseModel):
    bbox: list[int]
    label: str
    decision: str
    confidence: float


class PhotoPreview(BaseModel):
    annotated: str  # data URL
    faces: list[FaceBox]


class AbsentStudent(BaseModel):
    id: int
    name: str


class SessionSummary(BaseModel):
    course: str
    class_name: str = ""
    session_date: str
    photos: int
    faces_seen: int
    marked: list[str]
    already_marked: list[str]
    absent: list[str] = []
    absent_students: list[AbsentStudent] = []
    not_enrolled: list[str] = []
    flagged: int
    unknown: int
    spoofs: int
    previews: list[PhotoPreview] = []


class ReviewResolve(BaseModel):
    action: Literal["confirm", "dismiss"]
    student_id: int | None = None


class ManualAttendance(BaseModel):
    class_id: int
    student_id: int
    session_date: str
    action: Literal["mark", "unmark"]
