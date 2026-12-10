"""Student roster + enrollment (embeddings only) + right to erasure."""
from __future__ import annotations

import sqlite3

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from .. import db
from ..crypto import encrypt_vector
from ..deps import require_admin
from ..imaging import decode_image
from ..pipeline.engine import AttendanceEngine
from ..schemas import StudentCreate, StudentOut

router = APIRouter(prefix="/api/students", tags=["students"])


@router.post("", response_model=StudentOut, status_code=201)
def create_student(payload: StudentCreate, _: None = Depends(require_admin)):
    with db.get_conn() as conn:
        try:
            cur = conn.execute(
                """INSERT INTO students (name, roll_no, email, consented_at, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (payload.name, payload.roll_no, payload.email, payload.consented_at, db.utcnow()),
            )
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail="Roll number already exists") from exc
        db.log_action(conn, "student.create", payload.name)
        sid = cur.lastrowid
    return StudentOut(
        id=sid, name=payload.name, roll_no=payload.roll_no,
        email=payload.email, active=True, templates=0,
    )


@router.get("", response_model=list[StudentOut])
def list_students(_: None = Depends(require_admin)):
    with db.get_conn() as conn:
        rows = conn.execute(
            """SELECT s.*, COUNT(t.id) AS templates
               FROM students s LEFT JOIN face_templates t ON t.student_id = s.id
               WHERE s.active = 1 GROUP BY s.id ORDER BY s.name"""
        ).fetchall()
    return [
        StudentOut(
            id=r["id"], name=r["name"], roll_no=r["roll_no"], email=r["email"],
            active=bool(r["active"]), templates=r["templates"],
        )
        for r in rows
    ]


@router.post("/{student_id}/enroll")
async def enroll_faces(
    student_id: int,
    files: list[UploadFile] = File(...),
    _: None = Depends(require_admin),
):
    """Extract one embedding per uploaded photo. Raw photos are never stored."""
    engine = AttendanceEngine.instance()
    stored = skipped = 0
    with db.get_conn() as conn:
        student = conn.execute("SELECT id, name FROM students WHERE id = ?", (student_id,)).fetchone()
        if not student:
            raise HTTPException(status_code=404, detail="Student not found")

        for upload in files:
            image = decode_image(await upload.read())
            dets = engine.detector.detect(image)
            if not dets:
                skipped += 1
                continue
            # largest detected face
            chosen = max(dets, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
            x1, y1, x2, y2 = chosen.bbox
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                skipped += 1
                continue
            emb = engine.embed_face(image, (x1, y1, x2, y2)).astype("float32")
            conn.execute(
                """INSERT INTO face_templates (student_id, vector, dim, quality, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (student_id, encrypt_vector(emb.tobytes()), int(emb.size), float(chosen.confidence), db.utcnow()),
            )
            stored += 1

        db.log_action(conn, "student.enroll", f"student={student_id} templates={stored}")

    engine.invalidate_gallery()
    return {"student_id": student_id, "templates_stored": stored, "images_skipped": skipped}


@router.delete("/{student_id}/templates")
def clear_templates(student_id: int, _: None = Depends(require_admin)):
    """Remove all face templates of a student (attendance records are kept).

    Used to rebuild embeddings after adding/removing enrollment photos.
    """
    with db.get_conn() as conn:
        student = conn.execute("SELECT id FROM students WHERE id = ?", (student_id,)).fetchone()
        if not student:
            raise HTTPException(status_code=404, detail="Student not found")
        cur = conn.execute("DELETE FROM face_templates WHERE student_id = ?", (student_id,))
        db.log_action(conn, "student.templates.clear", f"student={student_id} removed={cur.rowcount}")
    AttendanceEngine.instance().invalidate_gallery()
    return {"student_id": student_id, "templates_removed": cur.rowcount}


@router.delete("/{student_id}")
def delete_student(student_id: int, _: None = Depends(require_admin)):
    """Right to erasure: templates and attendance rows cascade; review crops are purged."""
    from .. import config

    with db.get_conn() as conn:
        if not conn.execute("SELECT id FROM students WHERE id = ?", (student_id,)).fetchone():
            raise HTTPException(status_code=404, detail="Student not found")
        crops = conn.execute(
            """SELECT id, crop_path FROM review_queue
               WHERE crop_path IS NOT NULL AND resolution = ?""",
            (f"confirmed:{student_id}",),
        ).fetchall()
        for crop in crops:
            path = config.REVIEW_DIR / crop["crop_path"]
            if path.exists():
                path.unlink()
            conn.execute("UPDATE review_queue SET crop_path = NULL WHERE id = ?", (crop["id"],))
        conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
        db.log_action(conn, "student.delete", f"student={student_id} erased crops={len(crops)}")
    AttendanceEngine.instance().invalidate_gallery()
    return {"deleted": student_id}
