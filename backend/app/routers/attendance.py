"""Attendance sessions: multi-photo upload, records, review queue, CSV export."""
from __future__ import annotations

import csv
import io
import sqlite3
from datetime import date

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from .. import config, db
from ..deps import require_admin
from ..imaging import annotate_faces, decode_image, save_review_crop
from ..pipeline.engine import AttendanceEngine
from ..schemas import FaceBox, ManualAttendance, PhotoPreview, ReviewResolve, SessionSummary

router = APIRouter(prefix="/api/attendance", tags=["attendance"])


@router.post("/session", response_model=SessionSummary)
async def mark_session(
    class_id: int = Form(...),
    session_date: str = Form(default=""),
    files: list[UploadFile] = File(...),
    _: None = Depends(require_admin),
):
    """Process 2-3 class photos and mark attendance only for the class roster."""
    day = session_date or date.today().isoformat()
    with db.get_conn() as conn:
        cls = conn.execute("SELECT id, name, code FROM classes WHERE id = ?", (class_id,)).fetchone()
        enrolled = {
            r["student_id"]
            for r in conn.execute(
                "SELECT student_id FROM class_enrollments WHERE class_id = ?", (class_id,)
            ).fetchall()
        }
    if not cls:
        raise HTTPException(status_code=404, detail="Class not found")
    course = cls["code"]

    engine = AttendanceEngine.instance()
    if not engine.load_gallery():
        raise HTTPException(status_code=400, detail="No enrolled students yet")

    best: dict[int, tuple[float, str]] = {}
    faces_seen = unknown = spoofs = 0
    not_enrolled: list[str] = []
    review_items: list[tuple[str, float, float, tuple, object]] = []
    previews: list[PhotoPreview] = []

    for upload in files:
        image = decode_image(await upload.read())
        outcomes = engine.process_image(image)
        faces_seen += len(outcomes)
        photo_faces: list[FaceBox] = []
        for o in outcomes:
            d = o.decision
            if d.decision == "match" and d.student_id is not None:
                if d.student_id not in enrolled:
                    # recognized, but this person is not part of this class
                    not_enrolled.append(d.name or "")
                    photo_faces.append(
                        FaceBox(bbox=list(o.bbox), label=f"{d.name} (not in class)",
                                decision="not_enrolled", confidence=float(d.best_score))
                    )
                    continue
                cur = best.get(d.student_id)
                if cur is None or d.best_score > cur[0]:
                    best[d.student_id] = (d.best_score, d.name or "")
                label = d.name or ""
                confidence = d.best_score
            else:
                if d.decision == "spoof":
                    spoofs += 1
                    label = "Spoof"
                elif d.decision == "unknown":
                    unknown += 1
                    label = "Unknown"
                else:
                    label = f"? {d.name}"
                review_items.append((d.decision, d.best_score, d.margin, o.bbox, image))
                confidence = (
                    o.liveness.cnn_score
                    if d.decision == "spoof" and o.liveness.cnn_score is not None
                    else d.best_score
                )
            photo_faces.append(
                FaceBox(
                    bbox=list(o.bbox),
                    label=label,
                    decision=d.decision,
                    confidence=float(confidence or 0.0),
                )
            )
        previews.append(
            PhotoPreview(
                annotated=annotate_faces(image, [f.model_dump() for f in photo_faces]),
                faces=photo_faces,
            )
        )

    marked: list[str] = []
    already: list[str] = []
    with db.get_conn() as conn:
        for sid, (conf, name) in best.items():
            try:
                conn.execute(
                    """INSERT INTO attendance (student_id, course, session_date, marked_at, confidence, status)
                       VALUES (?, ?, ?, ?, ?, 'present')""",
                    (sid, course, day, db.utcnow(), conf),
                )
                marked.append(name)
            except sqlite3.IntegrityError:  # UNIQUE(student, course, date) -> no duplicates
                already.append(name)

        for reason, conf, margin, bbox, image in review_items:
            crop = save_review_crop(image, bbox, reason)
            conn.execute(
                """INSERT INTO review_queue (course, session_date, reason, confidence, margin, bbox, crop_path, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (course, day, reason, conf, margin, str(list(bbox)), crop, db.utcnow()),
            )
        roster_rows = conn.execute(
            """SELECT s.id, s.name FROM students s
               JOIN class_enrollments e ON e.student_id = s.id
               WHERE e.class_id = ? ORDER BY s.name""",
            (class_id,),
        ).fetchall()
        present = set(marked) | set(already)
        absent_students = [r for r in roster_rows if r["name"] not in present]
        absent = [r["name"] for r in absent_students]

        db.log_action(
            conn, "attendance.session",
            f"{course} {day}: marked={len(marked)} flagged={len(review_items)}",
        )

    return SessionSummary(
        course=course, class_name=cls["name"], session_date=day, photos=len(files),
        faces_seen=faces_seen, marked=marked, already_marked=already, absent=absent,
        absent_students=[{"id": r["id"], "name": r["name"]} for r in absent_students],
        not_enrolled=sorted(set(not_enrolled)), flagged=len(review_items),
        unknown=unknown, spoofs=spoofs, previews=previews,
    )


@router.get("")
def list_records(
    date_: str = Query(default="", alias="date"),
    course: str = Query(default=""),
    _: None = Depends(require_admin),
):
    day = date_ or date.today().isoformat()
    with db.get_conn() as conn:
        rows = conn.execute(
            """SELECT a.id, s.name, s.roll_no, a.course, a.session_date, a.marked_at,
                      a.confidence, a.status
               FROM attendance a JOIN students s ON s.id = a.student_id
               WHERE a.session_date = ? AND (? = '' OR a.course = ?)
               ORDER BY a.marked_at DESC""",
            (day, course, course),
        ).fetchall()
    return [dict(r) for r in rows]


@router.get("/review")
def list_review(resolved: int = Query(default=0), _: None = Depends(require_admin)):
    with db.get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM review_queue WHERE resolved = ? ORDER BY id DESC", (resolved,)
        ).fetchall()
    return [dict(r) for r in rows]


@router.get("/review/{item_id}/crop")
def review_crop(item_id: int, _: None = Depends(require_admin)):
    with db.get_conn() as conn:
        row = conn.execute("SELECT crop_path FROM review_queue WHERE id = ?", (item_id,)).fetchone()
    if not row or not row["crop_path"]:
        raise HTTPException(status_code=404, detail="No crop for this item")
    path = config.REVIEW_DIR / row["crop_path"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Crop file missing")
    return FileResponse(path, media_type="image/jpeg")


@router.post("/review/{item_id}/resolve")
def resolve_review(item_id: int, payload: ReviewResolve, _: None = Depends(require_admin)):
    with db.get_conn() as conn:
        row = conn.execute("SELECT * FROM review_queue WHERE id = ?", (item_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Review item not found")
        if row["resolved"]:
            raise HTTPException(status_code=409, detail="Already resolved")

        if payload.action == "confirm":
            if payload.student_id is None:
                raise HTTPException(status_code=422, detail="student_id required to confirm")
            if not conn.execute("SELECT id FROM students WHERE id = ?", (payload.student_id,)).fetchone():
                raise HTTPException(status_code=422, detail="Unknown student_id")
            try:
                conn.execute(
                    """INSERT INTO attendance (student_id, course, session_date, marked_at, confidence, status)
                       VALUES (?, ?, ?, ?, ?, 'confirmed')""",
                    (payload.student_id, row["course"], row["session_date"], db.utcnow(), row["confidence"]),
                )
            except sqlite3.IntegrityError:
                pass  # already marked for that session
            resolution = f"confirmed:{payload.student_id}"
        else:
            resolution = "dismissed"

        conn.execute(
            "UPDATE review_queue SET resolved = 1, resolution = ? WHERE id = ?",
            (resolution, item_id),
        )
        db.log_action(conn, "attendance.review", f"item={item_id} {resolution}")
    return {"id": item_id, "resolution": resolution}


@router.post("/manual")
def manual_attendance(payload: ManualAttendance, _: None = Depends(require_admin)):
    """Teacher override: mark or unmark one student for a class session."""
    with db.get_conn() as conn:
        cls = conn.execute("SELECT id, code FROM classes WHERE id = ?", (payload.class_id,)).fetchone()
        if not cls:
            raise HTTPException(status_code=404, detail="Class not found")
        student = conn.execute("SELECT id, name FROM students WHERE id = ?", (payload.student_id,)).fetchone()
        if not student:
            raise HTTPException(status_code=404, detail="Student not found")

        if payload.action == "mark":
            enrolled = conn.execute(
                "SELECT 1 FROM class_enrollments WHERE class_id = ? AND student_id = ?",
                (payload.class_id, payload.student_id),
            ).fetchone()
            if not enrolled:
                raise HTTPException(status_code=422, detail="Student is not enrolled in this class")
            conn.execute(
                """INSERT INTO attendance (student_id, course, session_date, marked_at, confidence, status)
                   VALUES (?, ?, ?, ?, NULL, 'manual')
                   ON CONFLICT(student_id, course, session_date)
                   DO UPDATE SET status = 'manual', marked_at = excluded.marked_at""",
                (payload.student_id, cls["code"], payload.session_date, db.utcnow()),
            )
            result = "marked"
        else:
            cur = conn.execute(
                "DELETE FROM attendance WHERE student_id = ? AND course = ? AND session_date = ?",
                (payload.student_id, cls["code"], payload.session_date),
            )
            result = f"unmarked ({cur.rowcount} row(s))"

        db.log_action(
            conn, "attendance.manual",
            f"{student['name']} {result} for {cls['code']} {payload.session_date}",
        )
    return {"student": student["name"], "class": cls["code"], "date": payload.session_date, "result": result}


@router.delete("/{record_id}")
def delete_record(record_id: int, _: None = Depends(require_admin)):
    """Remove one attendance record (teacher correction)."""
    with db.get_conn() as conn:
        row = conn.execute(
            """SELECT a.id, a.course, a.session_date, s.name
               FROM attendance a JOIN students s ON s.id = a.student_id WHERE a.id = ?""",
            (record_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Record not found")
        conn.execute("DELETE FROM attendance WHERE id = ?", (record_id,))
        db.log_action(conn, "attendance.delete", f"record={record_id} {row['name']} {row['course']} {row['session_date']}")
    return {"deleted": record_id}


@router.get("/export.csv")
def export_csv(
    date_: str = Query(default="", alias="date"),
    course: str = Query(default=""),
    _: None = Depends(require_admin),
):
    day = date_ or date.today().isoformat()
    with db.get_conn() as conn:
        rows = conn.execute(
            """SELECT s.roll_no, s.name, a.course, a.session_date, a.marked_at, a.confidence, a.status
               FROM attendance a JOIN students s ON s.id = a.student_id
               WHERE a.session_date = ? AND (? = '' OR a.course = ?)
               ORDER BY s.name""",
            (day, course, course),
        ).fetchall()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["roll_no", "name", "course", "date", "marked_at", "confidence", "status"])
    for r in rows:
        writer.writerow([r["roll_no"], r["name"], r["course"], r["session_date"],
                         r["marked_at"], r["confidence"], r["status"]])
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="attendance_{day}.csv"'},
    )
