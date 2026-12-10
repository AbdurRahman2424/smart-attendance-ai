# Smart Attendance System

Automated classroom attendance via face recognition, built for the A4 Complex
Computing Problem. Laptop runs the server; the teacher opens the UI on a phone
and uploads 2–3 class photos.

**Stack:** FastAPI (Python) backend + React (Vite) frontend + SQLite.

## Architecture

```
phone/browser ──► React UI ──► FastAPI
                                │
                     YOLO-face detection
                                │
                     liveness gate (texture + CNN)
                                │
                     FaceNet embedding (512-d)
                                │
             cosine match: threshold + margin (open-set)
                                │
              SQLite: attendance, review queue, audit log
```

Design decisions that are ours (not from any library):

- **Open-set rejection**: a face is accepted only if the best cosine score is
  above `MATCH_THRESHOLD` *and* the gap to the second-best student is above
  `MATCH_MARGIN`. Otherwise it becomes `unknown` / `ambiguous` and goes to the
  human review queue instead of being force-matched.
- **Liveness gate before recognition**: spoof-suspect faces never reach the
  recognizer, so a phone replay of an enrolled student cannot mark attendance.
- **Two liveness strategies**: classical texture analysis (LBP entropy + FFT
  high-frequency energy) and a small CNN classifier (optional weights).
- **Privacy by design**: only embeddings are stored (Fernet-encrypted); raw
  enrollment and class photos are processed in memory and discarded; flagged
  face crops are kept temporarily in the review queue with a retention purge.

## Quick start

### Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Runs in **mock mode** by default when the ML stack is absent (usable for
development and UI testing, not for real recognition).

### Frontend

```bash
cd frontend
npm install
npm run dev -- --host
```

Open `http://<laptop-ip>:5173` on the phone (same Wi-Fi). Vite proxies `/api`
to `http://localhost:8000`.

Production mode: `npm run build` once, then FastAPI serves `frontend/dist` at
`/` on port 8000.

### Real recognition pipeline

```bash
# CPU-only torch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# Python 3.14: facenet-pytorch's pins predate it, install without deps
pip install --no-deps facenet-pytorch
pip install requests tqdm ultralytics opencv-python-headless
# YOLO-face weights (5.6 MB)
curl -L -o ../models/yolo26n-face.pt \
  https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolo26n-face.pt
```

Then set `ATT_PIPELINE_MODE=auto` (default) or `real` to require the models.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `ATT_PIPELINE_MODE` | `auto` | `auto` / `real` / `mock` |
| `ATT_MATCH_THRESHOLD` | `0.60` | min cosine similarity to accept |
| `ATT_MATCH_MARGIN` | `0.08` | min gap between best and 2nd best |
| `ATT_DET_CONFIDENCE` | `0.50` | YOLO detection confidence |
| `ATT_LIVENESS` | `1` | enable liveness gate |
| `ATT_LIVENESS_TEXTURE_THRESHOLD` | `0.35` | texture strategy threshold |
| `ATT_LIVENESS_CNN_THRESHOLD` | `0.50` | CNN strategy threshold |
| `ATT_RETENTION_DAYS` | `30` | review-crop retention |
| `ATT_ENCRYPTION_KEY` | generated | Fernet key for embedding encryption |
| `ATT_ADMIN_API_KEY` | empty | if set, admin actions require `X-Admin-Key` |

Thresholds are deliberately configurable so the report can justify each
operating point with measured FAR/FRR.

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | pipeline status |
| `/api/stats` | GET | dashboard counters |
| `/api/students` | GET/POST | roster |
| `/api/students/{id}/enroll` | POST | upload enrollment photos → templates |
| `/api/students/{id}/templates` | DELETE | clear templates (rebuild embeddings) |
| `/api/students/{id}` | DELETE | right to erasure |
| `/api/classes` | GET/POST | classes |
| `/api/classes/{id}` | GET/DELETE | class detail / delete |
| `/api/classes/{id}/students` | POST | enroll students in a class |
| `/api/classes/{id}/students/{student_id}` | DELETE | remove student from a class |
| `/api/attendance/session` | POST | class photos + `class_id` → mark routed attendance |
| `/api/attendance` | GET | records by date/course |
| `/api/attendance/manual` | POST | teacher mark/unmark override |
| `/api/attendance/{id}` | DELETE | delete one attendance record |
| `/api/attendance/review` | GET | flagged faces |
| `/api/attendance/review/{id}/crop` | GET | flagged face thumbnail |
| `/api/attendance/review/{id}/resolve` | POST | confirm / dismiss |
| `/api/attendance/export.csv` | GET | CSV export |
| `/api/admin/purge` | POST | retention cleanup |
| `/api/audit` | GET | audit trail |

## Tests

End-to-end smoke test (works in mock mode; with the real pipeline pass a face photo):

```bash
# with the API running on :8000
python scripts/smoke_test.py
python scripts/smoke_test.py http://localhost:8000 --face /path/to/face.jpg
```

## Evaluation (report metrics)

Dataset layout: `data/eval/gallery/<name>/`, `genuine/<name>/`, `impostors/`,
`spoof/<attack_type>/`.

```bash
# public data -> eval layout
python scripts/prep_lfw.py  --src ../data/raw/lfw --out ../data/eval
python scripts/prep_casia.py --src ../data/raw/casia-fasd

# recognition + PAD metrics (writes reports/eval.json)
python scripts/evaluate.py --data ../data/eval --out ../reports/eval.json --roc-csv ../reports/roc.csv
python scripts/plot_roc.py  --csv ../reports/roc.csv --out ../reports/roc.png

# liveness threshold sweep, per strategy (writes reports/liveness.json)
python scripts/liveness_sweep.py --data ../data/eval --out ../reports/liveness.json
```

Outputs FAR/FRR/EER, ROC points, open-set precision/recall/F1, APCER/BPCER per
attack type (texture and CNN strategies), and latency. Measured numbers are in
`docs/results.md`.

Liveness CNN training (`data/liveness/{real,spoof}/`, optional
`--val-data data/liveness_val/{real,spoof}/` to keep subjects disjoint):

```bash
python scripts/train_liveness.py --epochs 15
```

## Project layout

```
attendance-system/
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI entrypoint
│   │   ├── config.py          # operating points (thresholds)
│   │   ├── db.py              # SQLite schema
│   │   ├── crypto.py          # template encryption
│   │   ├── imaging.py         # decode / review crops
│   │   ├── pipeline/
│   │   │   ├── detector.py    # YOLO-face / mock
│   │   │   ├── embedder.py    # FaceNet / mock
│   │   │   ├── liveness.py    # texture + CNN strategies
│   │   │   ├── matcher.py     # threshold + margin decision
│   │   │   └── engine.py      # per-photo orchestration
│   │   └── routers/           # students, attendance, admin
│   └── requirements*.txt
└── frontend/
    └── src/pages/             # Mark, Classes, Students, Review, Records
```
