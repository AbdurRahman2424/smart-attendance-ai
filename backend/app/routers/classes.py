"""Classes: a course section with an enrolled student roster.

Attendance sessions are tied to a class, and only students enrolled in that
class can be marked present.
"""
from __future__ import annotations

import sqlite3

from fastapi import APIRouter, Depends, HTTPException

from .. import db
from ..deps import require_admin
from ..schemas import ClassCreate, ClassOut, EnrollStudents

router = APIRouter(prefix="/api/classes", tags=["classes"])


@router.post("", response_model=ClassOut, status_code=201)
def create_class(payload: ClassCreate, _: None = Depends(require_admin)):
    code = payload.code.strip().upper()
    with db.get_conn() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO classes (name, code, created_at) VALUES (?, ?, ?)",
                (payload.name.strip(), code, db.utcnow()),
            )
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail="Class code already exists") from exc
        db.log_action(conn, "class.create", code)
        cid = cur.lastrowid
    return ClassOut(id=cid, name=payload.name.strip(), code=code, students=0)


@router.get("", response_model=list[ClassOut])
def list_classes(_: None = Depends(require_admin)):
    with db.get_conn() as conn:
        rows = conn.execute(
            """SELECT c.*, COUNT(e.student_id) AS students
               FROM classes c LEFT JOIN class_enrollments e ON e.class_id = c.id
               GROUP BY c.id ORDER BY c.code"""
        ).fetchall()
    return [
        ClassOut(id=r["id"], name=r["name"], code=r["code"], students=r["students"])
        for r in rows
    ]


@router.get("/{class_id}")
def class_detail(class_id: int, _: None = Depends(require_admin)):
    with db.get_conn() as conn:
        cls = conn.execute("SELECT * FROM classes WHERE id = ?", (class_id,)).fetchone()
        if not cls:
            raise HTTPException(status_code=404, detail="Class not found")
        students = conn.execute(
            """SELECT s.id, s.name, s.roll_no
               FROM students s JOIN class_enrollments e ON e.student_id = s.id
               WHERE e.class_id = ? ORDER BY s.name""",
            (class_id,),
        ).fetchall()
    return {
        "id": cls["id"], "name": cls["name"], "code": cls["code"],
        "students": [dict(s) for s in students],
    }


@router.post("/{class_id}/students")
def enroll_students(class_id: int, payload: EnrollStudents, _: None = Depends(require_admin)):
    added = 0
    with db.get_conn() as conn:
        if not conn.execute("SELECT id FROM classes WHERE id = ?", (class_id,)).fetchone():
            raise HTTPException(status_code=404, detail="Class not found")
        requested = sorted(set(payload.student_ids))
        existing = {
            r["id"]
            for r in conn.execute(
                f"SELECT id FROM students WHERE id IN ({','.join('?' * len(requested))})",
                requested,
            ).fetchall()
        } if requested else set()
        invalid = [sid for sid in requested if sid not in existing]
        if invalid:
            raise HTTPException(status_code=422, detail=f"Unknown student_id(s): {invalid}")
        for sid in requested:
            try:
                conn.execute(
                    "INSERT INTO class_enrollments (class_id, student_id, created_at) VALUES (?, ?, ?)",
                    (class_id, sid, db.utcnow()),
                )
                added += 1
            except sqlite3.IntegrityError:
                pass  # already enrolled
        db.log_action(conn, "class.enroll", f"class={class_id} added={added}")
    return {"class_id": class_id, "enrolled": added}


@router.delete("/{class_id}/students/{student_id}")
def remove_student(class_id: int, student_id: int, _: None = Depends(require_admin)):
    with db.get_conn() as conn:
        cur = conn.execute(
            "DELETE FROM class_enrollments WHERE class_id = ? AND student_id = ?",
            (class_id, student_id),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Student not enrolled in this class")
        db.log_action(conn, "class.unenroll", f"class={class_id} student={student_id}")
    return {"removed": student_id}


@router.delete("/{class_id}")
def delete_class(class_id: int, _: None = Depends(require_admin)):
    with db.get_conn() as conn:
        cur = conn.execute("DELETE FROM classes WHERE id = ?", (class_id,))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Class not found")
        db.log_action(conn, "class.delete", f"class={class_id}")
    return {"deleted": class_id}
