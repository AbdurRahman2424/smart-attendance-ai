"""Health, stats, retention purge, audit trail."""
from __future__ import annotations

from datetime import date, timedelta

from fastapi import APIRouter, Depends

from .. import config, db
from ..deps import require_admin
from ..pipeline.engine import AttendanceEngine

router = APIRouter(prefix="/api", tags=["admin"])


@router.get("/health")
def health():
    engine = AttendanceEngine.instance()
    return {
        "status": "ok",
        "pipeline_mode": config.PIPELINE_MODE,
        "detector": engine.detector.name,
        "embedder": engine.embedder.name,
        "liveness_enabled": config.LIVENESS_ENABLED,
        "admin_key_required": bool(config.ADMIN_API_KEY),
        "match_threshold": config.MATCH_THRESHOLD,
        "match_margin": config.MATCH_MARGIN,
    }


@router.get("/stats")
def stats(_: None = Depends(require_admin)):
    today = date.today().isoformat()
    with db.get_conn() as conn:
        students = conn.execute("SELECT COUNT(*) c FROM students WHERE active = 1").fetchone()["c"]
        templates = conn.execute("SELECT COUNT(*) c FROM face_templates").fetchone()["c"]
        present_today = conn.execute(
            "SELECT COUNT(DISTINCT student_id) c FROM attendance WHERE session_date = ?", (today,)
        ).fetchone()["c"]
        pending_review = conn.execute(
            "SELECT COUNT(*) c FROM review_queue WHERE resolved = 0"
        ).fetchone()["c"]
    return {
        "students": students,
        "templates": templates,
        "present_today": present_today,
        "pending_review": pending_review,
        "date": today,
    }


@router.post("/admin/purge")
def purge(_: None = Depends(require_admin)):
    """Retention policy: delete resolved review items and anything older than RETENTION_DAYS."""
    cutoff = (date.today() - timedelta(days=config.RETENTION_DAYS)).isoformat()
    removed = 0
    with db.get_conn() as conn:
        rows = conn.execute(
            "SELECT id, crop_path FROM review_queue WHERE resolved = 1 OR substr(created_at, 1, 10) < ?",
            (cutoff,),
        ).fetchall()
        for r in rows:
            if r["crop_path"]:
                path = config.REVIEW_DIR / r["crop_path"]
                if path.exists():
                    path.unlink()
                    removed += 1
        conn.execute(
            "DELETE FROM review_queue WHERE resolved = 1 OR substr(created_at, 1, 10) < ?",
            (cutoff,),
        )
        db.log_action(conn, "admin.purge", f"files={removed} retention={config.RETENTION_DAYS}d")
    return {"removed_files": removed, "retention_days": config.RETENTION_DAYS}


@router.get("/audit")
def audit(limit: int = 100, _: None = Depends(require_admin)):
    with db.get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (min(limit, 500),)
        ).fetchall()
    return [dict(r) for r in rows]
