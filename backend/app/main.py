"""Smart Attendance API - FastAPI entrypoint.

Run:  uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import config, db
from .routers import admin, attendance, classes, students


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="Smart Attendance API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(students.router)
app.include_router(classes.router)
app.include_router(attendance.router)
app.include_router(admin.router)

# Serve the built React app when it exists (single-origin production mode).
_frontend_dist = config.PROJECT_ROOT / "frontend" / "dist"
if _frontend_dist.exists():
    from fastapi.responses import FileResponse
    from fastapi import HTTPException

    app.mount("/assets", StaticFiles(directory=_frontend_dist / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        """SPA fallback: deep links like /students must return index.html."""
        if full_path.startswith("api"):
            raise HTTPException(status_code=404, detail="Not Found")
        root = _frontend_dist.resolve()
        candidate = (root / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(root):
            return FileResponse(candidate)
        return FileResponse(root / "index.html")
