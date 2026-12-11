# Deep Audit — 2026-12-10

Scope: everything except the spoofing dataset task (paused by instruction).

## Verified working

- Backend compiles; unit tests: **6 passed**.
- Real-mode smoke test: **ALL CHECKS PASSED** (student → class → class enrollment → face enrollment → class session → records → CSV → erasure → class cleanup).
- Frontend production build passes.
- SQLite integrity: `ok`; foreign-key violations: none.
- Live DB at audit time: 5 students, 1 class, 3 class enrollments, 34 templates, 15 attendance rows, 79 review rows (0 unresolved), 93 review crop files.
- No tracked data/model/DB/key files in git; no obvious secrets in tracked files.
- Server health endpoint returns the real pipeline (`yolo-face`, `facenet-vggface2`, liveness on).

## Fixed during this audit

1. **SPA path traversal:** the catch-all now resolves paths and requires them to stay inside `frontend/dist`.
2. **Stale smoke test:** updated to the class-based session API (`class_id`) and cleans up its class.
3. **Class enrollment validation:** unknown student IDs now return HTTP 422 instead of being silently skipped.
4. **Manual attendance validation:** “mark” now requires the student to be enrolled in the selected class.
5. **Review-confirm validation:** unknown student IDs return HTTP 422 instead of a database 500.
6. **Erasure completeness:** deleting a student now removes review-crop files for items resolved as that student.
7. **Enrollment quality value:** stores the chosen face’s confidence (previously always the first detection’s).
8. **Image bounds:** uploads are capped at 25 MP and resized to at most 2560×2560 to bound CPU/memory.
9. **Admin-key support:** health reports `admin_key_required`; sensitive GETs honor `X-Admin-Key` when a key is configured; the UI can store/send the key, including CSV and review-crop blob fetches.

## Important findings / remaining risks

1. **Auth is off by default.** With `ATT_ADMIN_API_KEY` unset, anyone who can reach the server can read/write attendance data. Do not expose it beyond a trusted LAN/demo network without setting a key.
2. **Detector semantics mismatch:** `models/yolov8n-face-students.pt` was fine-tuned on “student” body boxes (mAP50 0.919), not tight face boxes. It is **not** the app default. The app correctly uses the pretrained face detector whose boxes wrap faces. Do not swap defaults without retraining on face boxes.
3. **Template drift:** Pictures folders vs DB templates: Ahmad 4 files vs 3 templates; Abdur Rahman 11 files vs 10 templates. Rebuild embeddings after adding photos. Folder names also differ (`Abdur Rahman` vs DB `AbdurRahman`).
4. **Class roster incomplete:** class `AI-A` has 3 enrolled students, but the roster has 5. Attendance for Haider/Ahmad will be reported as recognized-but-not-in-class until they are enrolled.
5. **Legacy course strings:** attendance DB contains old free-text courses (`Ai`, `ai`, `ai `) from before classes existed. New records use the class code (`AI-A`).
6. **Review queue volume:** 93 crop files remain on disk even though all items are resolved; run the retention purge (`POST /api/admin/purge`) before submission.
7. **Eval spoof folder absent locally:** `data/eval/spoof/` is not present after earlier data loss/restore, while reports still reference prior runs. Rebuild it before claiming fresh PAD eval numbers. The newer SIW-based PAD work is separate: its scripts, measured results and report live in `pad/` (see `pad/README.md`); it was trained/evaluated on the GPU box and does not use `data/eval/`.
8. **Report placeholders remain:** group/date/dataset counts, hardware, screenshots, fairness, references, and contributions still need human completion.
9. **Consent not enforced in code:** `consented_at` is optional metadata. Enrollment is possible without a recorded consent date; treat signatures/process as a human gate.
10. **Large annotated responses:** session previews return base64 images; fine for demos, but a session-history feature should store thumbnails deliberately rather than returning many MB per response.

## Submission readiness estimate

- Demo system: ready to run locally.
- Report: draft complete with measured sections; needs your `[FILL]` items, screenshots, fairness honesty, references, and contributions.
- Data/ethics: needs consent signatures, 10+ usable photos per student, and your own spoof captures if the group wants per-attack numbers.
