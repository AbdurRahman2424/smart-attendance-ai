"""SQLite storage layer. Plain sqlite3 - no ORM, easy to audit for the privacy section."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator

from . import config

SCHEMA = """
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS students (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL,
    roll_no       TEXT UNIQUE,
    email         TEXT,
    active        INTEGER NOT NULL DEFAULT 1,
    consented_at  TEXT,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS classes (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    code       TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS class_enrollments (
    class_id   INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    PRIMARY KEY (class_id, student_id)
);

-- Only embeddings are stored, never raw enrollment photos.
CREATE TABLE IF NOT EXISTS face_templates (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id  INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    vector      BLOB NOT NULL,          -- Fernet-encrypted float32 bytes
    dim         INTEGER NOT NULL,
    quality     REAL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS attendance (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id   INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    course       TEXT NOT NULL,
    session_date TEXT NOT NULL,        -- YYYY-MM-DD
    marked_at    TEXT NOT NULL,
    confidence   REAL,
    status       TEXT NOT NULL DEFAULT 'present',  -- present | confirmed
    UNIQUE (student_id, course, session_date)
);

-- Faces the system refused to decide: unknown, ambiguous, spoof-suspect.
CREATE TABLE IF NOT EXISTS review_queue (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    course       TEXT,
    session_date TEXT,
    reason       TEXT NOT NULL,        -- unknown | ambiguous | spoof | low_quality
    confidence   REAL,
    margin       REAL,
    bbox         TEXT,
    crop_path    TEXT,
    resolved     INTEGER NOT NULL DEFAULT 0,
    resolution   TEXT,                 -- confirmed:<student_id> | dismissed
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    actor      TEXT,
    action     TEXT NOT NULL,
    detail     TEXT,
    created_at TEXT NOT NULL
);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    config.ensure_dirs()
    with get_conn() as conn:
        conn.executescript(SCHEMA)


def log_action(conn: sqlite3.Connection, action: str, detail: str = "", actor: str = "system") -> None:
    conn.execute(
        "INSERT INTO audit_log (actor, action, detail, created_at) VALUES (?, ?, ?, ?)",
        (actor, action, detail, utcnow()),
    )
