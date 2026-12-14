# Viva Deep-Dive: How the AI Runs, How Data Comes In, How Data Goes Out

**Smart Attendance via Face Recognition (+ Anti-Spoofing / PAD Extension)**
**Viva date:** 15 December 2026 · **Group:** Mian AbdurRahman Qayyum (03-134242-039), Abdullah Akbar (03-134242-005)
**Companion documents:** `docs/viva-prep.md` (general prep), `docs/results.md` (measured results), `pad/REPORT.md` (PAD extension)

> **How to use this document (read this first).**
> - **Tonight:** read Parts A–D (§1–§7) slowly. That is the whole AI story in order: data in → detection → liveness → embedding → matching → decisions out.
> - **Tonight also:** skim Part E (§8) so you can answer "how was each model trained?" without mixing up the four models.
> - **Tomorrow morning:** read the cheat-sheet (§11), the 2-minute answer (§12.1) and the rapid-fire Q&A (§10). Quote **only** numbers from §11.
> - Every measured number below traces to `docs/results.md`, `pad/REPORT.md`, `pad/results/`, or code you can open live. Illustrative arithmetic examples are labelled *(illustration)* — they use round numbers to show the maths, not measured results.
> - **Golden rule for anything unmeasured at 40 faces / demographic fairness / live screen-replay success:** *"We didn't measure that; here is why, and here is how we would."* That sentence is worth marks. Never invent a number in the viva room.

---

# PART A — THE WHOLE SYSTEM AS ONE DATA JOURNEY

## 1. The 30-second mental model

There are **three different journeys** for data in this project. Examiners lose students who mix them up, so keep them separate:

1. **Enrollment journey (data comes IN, trusted moment).** Teacher uploads a student's photos → system detects the face → embeds it → stores the embedding **encrypted** as a template. No attendance is marked here.
2. **Attendance journey (data comes IN, untrusted moment).** Teacher uploads 2–3 classroom photos → system detects faces → **liveness gate first** → embeds survivors → compares against stored templates → routes each face to *marked / flagged-for-review / ignored* → writes attendance rows → returns a summary to the screen.
3. **Training journeys (offline, before the demo).** Four separate model stories: (a) two **pretrained** models we use as-is (YOLO-face detector, FaceNet embedder), (b) one CNN **we trained** (app liveness), (c) one detector fine-tuning **experiment** (not deployed), (d) the **PAD extension** models trained on a GPU box. Training never happens inside the running app.

One sentence that covers the AI: *"The AI never outputs a name directly — it outputs numbers (boxes, scores, a 512-number vector, cosine similarities), and our own decision logic turns those numbers into marked / flagged / absent, refusing to guess when the numbers are weak."*

### 1.1 Master diagram — where data enters and leaves

```
DATA IN                                    AI PIPELINE (per photo)                         DATA OUT
─────────                                  ───────────────────────                         ─────────
Teacher uploads
2–3 class photos ──┐
                   │   decode+bound ──► YOLO-face detect @1280 ──► boxes (x1,y1,x2,y2,conf)
Enrollment photos ─┤        │                    │
                   │        │             per face: 20%-padded crop ──► LIVENESS (texture+CNN)
Stored templates ──┤        │                    │                     spoof? ──► STOP: review queue, never embedded
(DB, encrypted) ───┘        │             per live face: 40%-padded crop ──► MTCNN align ──► FaceNet ──► 512-d vector
                            │                                                                     │
                            │                                              cosine vs every template (per-student best)
                            │                                                                     │
                            │                                              threshold 0.60 + margin 0.08 decision
                            ▼                                                                     ▼
                    raw photos kept only          ┌──────────────┬──────────────┬──────────────────┐
                    in memory; flagged            │ match + in   │ match + NOT  │ unknown /        │
                    face crops saved              │ class        │ in class     │ ambiguous / spoof│
                    to disk for review            ├──────────────┼──────────────┼──────────────────┤
                                                  │ attendance   │ preview only │ review_queue row │
                                                  │ row 'present'│ "not in      │ + crop JPG on    │
                                                  │ (or already_ │  class"      │ disk             │
                                                  │  marked)     │              │                  │
                                                  └──────────────┴──────────────┴──────────────────┘
                                                        │                │
                                            SessionSummary JSON ◄── marked / already / absent(+IDs) / flagged counts
                                            + annotated previews (base64, response only, never saved)
Teacher actions AFTER AI:  manual mark/unmark · review confirm/dismiss · delete record · CSV export · purge crops
All of the above write an audit_log entry.
```

Code map for this diagram: `backend/app/pipeline/engine.py` (orchestrator), `detector.py`, `liveness.py`, `embedder.py`, `matcher.py`; routing/session merge in `backend/app/routers/attendance.py`; enrollment in `backend/app/routers/students.py`; image bounds in `backend/app/imaging.py`; encryption in `backend/app/crypto.py`; thresholds in `backend/app/config.py`.

## 2. Data IN — exactly what enters, and what happens before any AI runs

**Teacher Q: "Walk me through what happens from the moment I press upload."**

1. **Upload.** The browser sends a multipart form: image files + `class_id` + optional `session_date` (defaults to today). On phones this is a file input with `capture="environment"` — deliberately *not* live camera streaming (`getUserMedia` needs HTTPS; a file picker works over plain HTTP on a classroom LAN). Same endpoints serve enrollment photos.
2. **Decode + bound (`imaging.decode_image`).** Bytes are opened with Pillow and converted to **RGB**. Two hard bounds before any model sees the image:
   - `Image.MAX_IMAGE_PIXELS = 25,000,000` — a decompression-bomb guard (a tiny file can decode to a gigantic pixel array and exhaust memory; the cap rejects it).
   - Thumbnail to at most **2560×2560** (Lanczos resampling) — bounds CPU/memory on phone screenshots while keeping faces detectable.
   - Undecodable bytes → **HTTP 400 "Invalid image file"**. Nothing downstream runs.
3. **Representation.** After this step the photo is a NumPy array of shape `H×W×3`, uint8 RGB, values 0–255. *Every* model in the pipeline consumes crops of this one array. If the examiner asks "what is an image to the computer?" — answer this: a 3-D array of numbers; a face crop is a sub-array; a CNN input is that sub-array resized and rescaled.
4. **What is NOT stored.** The raw class photo is processed in memory and discarded. The only image bytes written to disk anywhere are **flagged-face crops** for human review (§6.3). Annotated previews are returned in the API response only and never saved (§6.4).

**Teacher Q: "What data does the system already hold before a session starts?"**

- **Students** (name, roll_no unique, email, consent date metadata, active flag).
- **Face templates:** 34 live today for 5 volunteers (Haider 3, Mazin 4, Hamza 14, Ahmad 3, AbdurRahman 10). One row per enrollment photo: the 512-d embedding encrypted (§5.4), `dim=512`, `quality` = the detector confidence of the chosen face.
- **Classes + rosters:** class `AI-A` exists; only 3 of the 5 students are enrolled in it (Haider and Ahmad are not yet — fix before the demo, or demo it deliberately as the "recognized but not in class" case).
- At session start the engine loads the **gallery**: all templates of *active* students, decrypted once into memory and cached (`AttendanceEngine.load_gallery`). The cache is invalidated on enrollment, template-clear, or student deletion. Note the gallery is *all* active students, not just the class roster — the class check happens later, in routing (§6.2). That is what makes "recognized but not in this class" detectable at all.

## 3. Step 1 of the AI — Detection: YOLO-face finds the faces

**Teacher Q: "How does the AI know where the faces are?"**

- **Model:** pretrained YOLO-face (`models/yolo26n-face.pt`, class `YoloFaceDetector` in `detector.py`), run via Ultralytics. YOLO is a **one-stage detector**: a single forward pass over the whole image produces candidate boxes with confidences, instead of first proposing regions and then classifying each (two-stage style). One pass is why a whole class photo can be processed in ~181 ms at 1280px on this CPU (§9.2).
- **Input size 1280** (`ATT_DET_IMG_SIZE`, default 1280): the model internally scales the photo to 1280px. This was a *measured* choice, not a default — see §9.2: at the library default 640 it misses ~2/3 of faces in a 4K classroom photo; 1280 gives recall 0.766 at similar latency.
- **Confidence floor 0.50** (`ATT_DET_CONFIDENCE`): boxes below 0.50 domain confidence are discarded inside the model call, so the pipeline only ever sees plausible faces. *(Illustration of the idea: a box scored 0.93 is "almost certainly a face at this location"; 0.31 is probably classroom clutter and never reaches liveness.)*
- **Output per face:** `(x1, y1, x2, y2)` pixel coordinates + confidence. Non-maximum suppression inside YOLO merges overlapping duplicate boxes for the same face into one — this is standard YOLO behaviour; our code simply consumes the surviving boxes.
- **Clamping (`engine.process_image`):** boxes are clamped to image bounds; empty boxes (`x2<=x1 or y2<=y1`) are skipped. Cheap insurance against model edge cases.

**Teacher Q: "Why not the detector you fine-tuned to mAP50 0.919?"** *(The classic trap — know it cold.)*

Because that fine-tuned model was trained on **student-body boxes**, not tight face boxes. The app needs a *tight face crop* to align and embed; a body box is the wrong input to FaceNet. So the fine-tune is reported honestly as a classroom-detection **experiment** (mAP50 0.9188 on its own test split), while the deployed detector stays the pretrained YOLO-face. Never claim the app runs the fine-tuned weights for faces. Full story in §8.3.

**Failure mode to volunteer:** detector recall on the annotated 4K test photos is 0.766 — the misses are mostly small, occluded, back-row faces. Detection is the recall ceiling of the whole system: a face never detected can never be embedded, matched, or flagged. Proposed fix (future work): tiling — run detection on quadrants of the photo as well as the whole.

## 4. Step 2 of the AI — Liveness gate: "is this a live person, or a photo of one?"

Security-critical ordering: **liveness runs before embedding, and a spoof-suspect face never reaches the recognizer.** Quote from the engine docstring: *"a phone replay of an enrolled student cannot mark attendance."* Even a perfect face match is worthless if the presenter is a photograph.

Each detected face gets a **20%-padded crop** (`_pad_bbox(..., ratio=0.2)` — box expanded by 20% of its width/height each side, clamped to the image *(illustration: box 200×250 px → pad 40 px horizontally, 50 px vertically)*). The crop is scored by two independent strategies; both scores are always computed so each can be evaluated separately:

### 4.1 Strategy 1 — Texture (classical, no learning)

`TextureLiveness.score` on the grayscale crop (gray = 0.299R + 0.587G + 0.114B):

- **LBP histogram entropy.** For each pixel, compare its 8 neighbours to the centre pixel → an 8-bit Local Binary Pattern code. Build the 256-bin histogram of codes over the crop; entropy `−Σ p·log₂p`, normalised by 8 bits. Real skin has richer local texture → higher entropy; printed/screen faces are flatter.
- **High-frequency FFT energy.** 2-D FFT of the crop; fraction of magnitude outside a low-frequency disc of radius `min(h,w)/8`. Print dot patterns and screen moiré push energy to high frequencies.
- **Score** `= clip(0.7·entropy + 0.3·min(hf/0.2, 1), 0, 1)` — a hand-weighted blend, P(live)-like in [0,1].

Measured verdict (say it plainly, it earns trust): **texture is useless against print attacks — APCER 1.000 at threshold 0.5** (it accepts every print attack), while never rejecting a real face (BPCER 0.000). Cheap and explainable, but no security. That measured failure is *why* the CNN exists.

### 4.2 Strategy 2 — CNN (learned, ours)

`CnnLiveness`: our small binary conv-net (`build_spoof_net`, ~94k parameters), input **80×80×3** (crop resized, pixels /255):

| Stage | Operation | Intuition to say out loud |
|---|---|---|
| 1 | Conv 3→32 (3×3, stride 2) + BatchNorm + ReLU + MaxPool | Edges/texture detectors; stride+pool shrink spatial size |
| 2 | Conv 32→64 + BN + ReLU + MaxPool | Print dots, moiré, screen-grid patterns |
| 3 | Conv 64→128 + BN + ReLU | Higher-level spoof traces |
| 4 | AdaptiveAvgPool→1×1, Flatten, Dropout(0.3), Linear 128→1, **Sigmoid** | Output = P(real) in [0,1] |

- CPU cost ≈ **0.58 ms/face** — negligible next to detection/embedding.
- **Operating logic (`LivenessChecker.check`):** if CNN weights are loaded, the CNN decides at threshold **0.50** (`ATT_LIVENESS_CNN_THRESHOLD`); texture is only the fallback when no CNN weights exist (threshold 0.35, `ATT_LIVENESS_TEXTURE_THRESHOLD`). If `ATT_LIVENESS=0`, everything passes with reason "liveness disabled" (dev only). Examiner sentence: *"Texture is the safety net, CNN is the decision-maker."*
- Measured: CNN **APCER 0.300 @0.5 / 0.150 @0.7** on print attacks; BPCER 0.010 on clean LFW reals but **0.089 on webcam-quality reals** — domain lesson: calibrate thresholds on the deployment camera (§9.3).
- Training story (three measured lessons, §8.2): full-frame training failed on crops (APCER 0.65) → retrain on YOLO crops (0.12) → add LFW reals (BPCER 0.47→0.01).

**Teacher Q: "Why 0.5 and not 0.7, if 0.7 halves the print-attack success?"**
Because raising the threshold linearly trades APCER for BPCER: at 0.7, webcam BPCER rises to 0.200 — one in five *real* students rejected to manual review. Attendance policy: a false reject costs a teacher glance at the review queue; a false accept is a successful fraud. We keep 0.5 as the balance and state the trade-off openly (§9.3 table).

## 5. Step 3 + 4 of the AI — Alignment, embedding, storage, matching

### 5.1 Alignment (MTCNN): why faces must be straightened before embedding

The same person photographed with head tilted, or shifted in the frame, should still produce the same embedding. So before FaceNet, the face is **aligned to a canonical pose**:

- The crop here is padded more generously — **40%** (`ratio=0.4`, `embed_face`) — because tight crops empirically break the aligner (measured; repeat this, examiners love a measured preprocessing detail).
- **MTCNN** (Multi-task Cascaded CNN) finds facial landmarks (eyes, nose, mouth corners) in a cascade and warps the crop so the landmarks land in fixed positions, outputting **160×160**. Config in code: `image_size=160, margin=32, keep_all=False, post_process=True`. `margin=32` is deliberate — extra context pixels around the detected face so landmark detection doesn't fail at the edges.
- **Fallback:** if alignment returns None, plain resize to 160×160 with `(x−127.5)/128` normalisation. Same-person consistency degrades, but the pipeline never crashes on an unalignable face.

### 5.2 Embedding (FaceNet): turning a face into 512 numbers

- **Model:** `InceptionResnetV1` pretrained on VGGFace2 (`facenet_pytorch`), run with `torch.no_grad()` — pure inference, no learning at runtime. Device: CUDA if available, else CPU (the demo laptop runs CPU).
- **Output:** a **512-dimensional** float vector, **L2-normalised** (`emb / ||emb||`) so its length is exactly 1 and only its *direction* carries identity.
- **The key lecture concept — embedding vs classification:** FaceNet is *not* a classifier with one output per student. It is trained (FaceNet-family triplet-style objective on millions of faces) so that embeddings of the **same person are close** and of **different people are far**, regardless of who they are. Consequence: **enrolling a brand-new student does not retrain anything** — we just store their embedding(s) and start comparing against them. This is why the system is *open-set*: it can see a person it has never enrolled and say "unknown" instead of forcing the nearest name (§5.3).
- Same-person photos differ in light/pose/expression, so multiple templates per student (34 templates / 5 students) cover that variation.

**Teacher Q: "Is 512 numbers basically storing the photo?"**
No. An embedding is a lossy, one-way summary tuned for identity — you cannot reconstruct the photo from it (unlike a thumbnail). But it *is* biometric data: it can be matched against other embeddings, so we still encrypt it (§5.4) and treat deletion as erasure (§6.5).

### 5.3 Matching (our decision logic — the part that is ours)

`matcher.match_embedding` — cosine similarity + threshold + margin:

1. **Cosine** between probe embedding and every gallery template: `cos = (a·b)/(||a||·||b||)`, in [−1, 1], empirically in [0,1] for FaceNet vectors. Because embeddings are unit-normalised, cosine ≈ dot product, and it measures the *angle* between identity directions — insensitive to overall brightness/contrast scale. *(Illustration: probe (1,0), template (0.8,0.6) — both unit length — cosine = 0.8.)*
2. **Per-student aggregation first:** each student's score = their *best* template score. This is deliberate and unit-tested: without it, one student's two similar templates could occupy 1st **and** 2nd place and fake an "ambiguous" margin.
3. **Rank students** by score → best, second-best, gap = best − second.
4. **Decision:**
   - `best < 0.60` → **unknown** ("below_threshold") — a stranger, or a face too unlike anyone enrolled. We never force the nearest name (that is what "open-set" means).
   - `best ≥ 0.60` but `gap < 0.08` → **ambiguous** ("small_margin") — two students look alike; a human decides.
   - otherwise → **match** ("ok").
5. **Empty gallery** → unknown with reason `empty_gallery` (session endpoint additionally refuses with HTTP 400 "No enrolled students yet").

**Teacher Q: "Why 0.60 and 0.08 — where did those numbers come from?"**
Measured on LFW (§9.1): at threshold 0.60, **FAR = 0.000** (0/80 impostors accepted) and FRR = 0.0899, F1 = 0.950. The EER point is 0.5308 (EER 0.0630) — lower threshold would accept more genuine (good) but start accepting impostors (bad). For attendance, a wrong-person mark is worse than a manual check, so we deliberately operate *above* EER, trading recall for zero measured false accepts. Margin 0.08 exists for look-alikes: near-ties go to review instead of a coin-flip. Thresholds live in `config.py` precisely so each operating point can be justified with these FAR/FRR numbers.

### 5.4 Storage of templates (data at rest)

- Embedding bytes (`float32`, 512×4 = 2048 bytes) → **Fernet encryption** (AES-128-CBC + HMAC-SHA256, `crypto.py`) → BLOB in `face_templates`. A copied database alone is useless without the key.
- Key lives **outside** the DB: `data/secret.key` created once with mode `0600`, or `ATT_ENCRYPTION_KEY` env. Key file and DB are gitignored — verified no secrets/models/DB tracked in the (now public) repo.
- Honest consequences to state if asked: wrong/tampered key → explicit decryption error, no silent garbage matches; **losing the key loses all templates** — recovery is re-enrollment, which is acceptable because enrollment photos are re-takeable and raw photos are (deliberately) not kept.

### 5.5 Enrollment path (the trusted data-in journey, in code)

`POST /api/students/{id}/enroll`: per uploaded photo → decode/bound → detect → **largest-area face wins** (`max(dets, key=area)`) → embed via the *identical* `embed_face` used at attendance time (so enrollment and probe crops are consistent — same padding, same aligner) → encrypt + store. Photos with no detected face are counted `images_skipped`. **Liveness is intentionally not the gate here**: enrollment is supervised by the teacher looking at the student — it is the trusted moment. The corresponding threat (enrolling someone else's photo) is mitigated procedurally (consent + supervised enrollment), and you should say so.

## 6. Data OUT — routing, persistence, and what the teacher sees

### 6.1 Per-face routing inside a session (`mark_session`)

| AI outcome | Condition | Goes to | Teacher sees |
|---|---|---|---|
| `match` | student enrolled **in this class** | candidate mark (best score per student across all photos kept) | name in *Marked* |
| `match` | student **not** in this class | preview only, `not_enrolled` list — **not** marked, **not** queued | "Name (not in class)" |
| `unknown` | best cosine < 0.60 | review queue | "Unknown" + crop to inspect |
| `ambiguous` | gap < 0.08 | review queue | "? Name" + crop |
| `spoof` | liveness failed (never embedded) | review queue | "Spoof" (red) + crop |

### 6.2 Merging 2–3 photos into one session

- Across photos, each student keeps their **highest-confidence** match — one person standing in three photos is marked once, at their best score.
- Insert relies on the DB schema guarantee `UNIQUE(student_id, course, session_date)`: a duplicate insert raises `IntegrityError` → counted as **already_marked**. Duplicate protection is a *database constraint*, not application hope — re-uploading the same photos returns "already marked", never double rows.
- **Absent** = class roster − (marked ∪ already_marked), returned both as names and as `absent_students` **with IDs** — that ID list is what powers the Mark-page **"Mark present"** button per absent student (teacher manual override, §6.6). Remember this when asked "can the teacher mark someone the AI missed?" — yes, in two places (session result button + Records page dropdown filtered to the class roster).

### 6.3 Review queue (humans decide the hard cases)

Row per flagged face: reason (`spoof`/`unknown`/`ambiguous`), confidence, margin, bbox string, course/date, and the **crop JPG on disk** (quality 85, UUID filename, face only — never the full class photo). Teacher resolves: **confirm** (chooses the student → attendance row status `confirmed`) or **dismiss**. Crops are personal data: retention purge (`POST /api/admin/purge`) removes resolved/expired (> `RETENTION_DAYS`, default 30) rows and unlinks files; right-to-erasure also deletes confirmed crops (§6.5).

### 6.4 Response to the teacher (SessionSummary + previews)

JSON: course/class/date, photos count, `faces_seen`, `marked`, `already_marked`, `absent`, `absent_students[{id,name}]`, `not_enrolled`, `flagged`, `unknown`, `spoofs`, and per-photo **annotated previews**: boxes coloured by decision (green match, amber ambiguous, blue unknown, red spoof) with name + confidence %, downscaled to max width 1280, JPEG quality 82, base64 data URL — **in the response only, never written to disk**. (Honest engineering note: previews make responses large; fine for 2–3 photos, a scaling consideration beyond that.)

### 6.5 Records, CSV, manual override, erasure, audit (all data-out paths)

- **Records list** (`GET /api/attendance?date=&course=`): joins attendance→students; shows status (`present` auto / `confirmed` via review / `manual`), confidence (NULL for manual marks — the AI produced no score, and the UI shows that honestly), marked_at.
- **CSV export**: columns `roll_no,name,course,date,marked_at,confidence,status`, date/course filtered, header-aware download (works when the admin key is set, because browsers fetch it with the `X-Admin-Key` header from localStorage — an `<a>` link couldn't).
- **Manual override** (`POST /api/attendance/manual`): mark requires class enrollment (else **422**), unknown student → **404**; upserts with status `manual`. Unmark deletes the row and reports rows affected. Covered by smoke checks (unmark → mark → unknown rejected).
- **Right to erasure** (`DELETE /api/students/{id}`): FK cascades remove templates/enrollments/attendance; confirmed review-crop files are unlinked and nulled first; gallery cache invalidated; audit entry written. Withdrawal of consent = this endpoint.
- **Audit log**: every create/enroll/session/manual/review/delete/purge action logged with actor + detail + timestamp (`GET /api/audit`). *"Who marked this person, when, and how (AI/review/manual)?"* is always answerable — status column + audit trail.
- **Health/stats endpoints** expose pipeline state for the demo and for safety: `/api/health` must show `detector:"yolo-face"`, `embedder:"facenet-vggface2"`, `liveness_enabled:true`. If it ever shows `mock`, real weights failed to load — in `auto` mode the system falls back to a deterministic mock embedder **for plumbing tests only, never a recognizer**; set `ATT_PIPELINE_MODE=real` to fail loudly instead. Check this before any demo.

# PART B — HOW EACH AI MODEL WAS TRAINED (AND WHICH ONES WE DID NOT TRAIN)

## 7. The four-model honesty map

| # | Model | Role at runtime | Who trained it | Training data |
|---|---|---|---|---|
| 1 | YOLO-face (`yolo26n-face.pt`) | Detect faces @1280 | Pretrained (public weights) | External face-detection data (not ours) |
| 2 | FaceNet InceptionResnetV1 (VGGFace2) | 512-d embedding | Pretrained (public weights) | VGGFace2-scale identity data (not ours) |
| 3 | Liveness CNN (`build_spoof_net`, 80×80) | P(real) gate in app | **Trained by us** (`scripts/train_liveness.py`) | CASIA-FASD print attacks + reals, + LFW reals |
| 4 | PAD models (MobileNetV3-Small / ResNet-18) | Extension / research prototype, **not wired as app gate** | **Trained by us** on GPU box (`pad/`) | SIW (7,586 frames) + Axon samples |
| — | Fine-tuned `yolov8n-face-students.pt` | **Experiment only, not deployed** | Fine-tuned by us | 515 annotated classroom images (body boxes) |

Examiner sentence: *"Two models are pretrained and evaluated by us; two are trained by us; one fine-tune is reported as an experiment because we caught our own label mismatch."* Pretrained ≠ unexamined: we measured detector resolution, recognition operating points, and failure modes on held-out data.

### 7.1 Pretrained models: transfer learning in one paragraph

Both runtime models arrive with weights learned elsewhere on large data. We *transfer* them: freeze the networks, run inference, and spend our effort on (a) correct preprocessing (padding/alignment — §5.1), (b) measuring/calibrating decision thresholds on *our* deployment-like data (LFW protocol, §9.1), and (c) the decision logic around them (threshold+margin, routing). Retraining FaceNet on 5 volunteers would be absurd — the lecture point is choosing the right tool per data scale: transfer where data is scarce, train where the task is specific (liveness cues, PAD).

### 7.2 Our liveness CNN training (`train_liveness.py`)

- **Data:** folders `real/` (label 1.0) vs `spoof/` (label 0.0) — CASIA-FASD printed-photo attacks and bona-fide faces; LFW real faces mixed into the real class. Preprocessing **identical to inference**: YOLO-detected crops, 20% pad, resize 80×80, pixels /255.
- **Lesson 1 (train/test mismatch):** first version trained on **full frames** → APCER **0.65** on face crops at test time. The model learned frame context, not face texture. Fix: train on the same crops inference will produce → APCER **0.12** on training-time validation.
- **Lesson 2 (real-class coverage):** adding LFW reals cut LFW BPCER **0.47 → 0.01**. "Real" is a broad class; narrow training reals make the model reject legitimate-but-different-looking real faces.
- **Splits:** CASIA train subjects vs test subjects — **subject-disjoint**, no identity leakage (same principle as PAD).
- **Recipe (script):** Adam (lr 1e-3 default), **BCELoss** on the sigmoid P(real) output (binary: real=1), batch 16, augmentation = random horizontal flip + brightness jitter ×U(0.85,1.15); val accuracy printed per epoch at threshold 0.5. Epoch-budget ablation (12 vs 30 epochs, identical protocol, n=1,782 spoof / 943 webcam / 999 LFW): 30 epochs clearly better false-reject behaviour at equal attack success (e.g. @0.5: APCER 0.146 vs 0.155, webcam BPCER 0.028 vs 0.076) — we keep the 30-epoch model at threshold 0.5.
- **Capacity note:** this architecture beat a smaller net (APCER 0.095 vs 0.146 @0.5 in the capacity ablation) at 0.58 ms/face — capacity was nearly free here.

### 7.3 Detector fine-tuning experiment (why it exists and why it is NOT in the app)

- **Goal:** adapt a detector to classroom photos. 515 annotated classroom images; `yolov8n-face` (5-landmark pose format, boxes kept, keypoints invisible), imgsz 640.
- **GPU failed repeatedly** on the RTX 5060 Ti across v8/v10/v26, AMP/cuDNN/deterministic off, batch 1–8: CUDA runtime errors (`GET was unable to find an engine`, `CUDA error: unknown error`) in ultralytics loss ops — a torch 2.11+cu128/Blackwell issue. Simple CNN training on the same GPU worked fine — an important nuance if asked "was the GPU broken?" (No: specifically ultralytics training ops.)
- **CPU fallback succeeded:** 2 epochs → mAP50 **0.803**; +6 more → **mAP50 0.919**, mAP50-95 0.654, precision 0.809 / recall 0.925 (55-image test, 989 instances). Pretrained on this test split scored 0.000 — the classroom domain gap is real.
- **The catch (volunteer it):** annotations are **student/body boxes**. The app needs tight *face* boxes for alignment/embedding, so this model is a student detector, not the app's face detector. Deployed default stays pretrained YOLO-face. Lesson for the viva: *fine-tuning fixes domain gap only if your labels match your downstream task.*

### 7.4 PAD extension training (the anti-spoofing project, `pad/`)

Trained on the GPU box (RTX 5060 Ti 16 GB, torch 2.11.0+cu128, ~3 s/epoch). Full detail: `pad/REPORT.md`.

**Data audit first.** SIW: 7,586 RGB JPGs, 0 unreadable, 0 duplicate hashes; 6,076 real / 1,510 spoof; 57 subjects but only **12 have spoof frames**; 321–462px already-tight crops. Kaggle's provided splits **leak subjects** (test↔val share people) → discarded. Axon releases are **sample-only** despite advertising 5,000+/7,000+ attacks: 5 real JPGs + 5 screen videos; 15 print videos (1.15 GB, downloaded with explicit approval). No subject IDs in Axon → split unit = *video*. SIW spoof filenames contain an undocumented medium field (values 2/3) → treated as one `spoof` class; documented print/screen labels come only from Axon folder names, used for the medium classifier.

**Split by subject, never by image** (seed 42, 70/15/15, **zero subject overlap**, stratified so spoof-bearing subjects appear in every split):

| Split | Subjects | Real | Spoof | Total |
|---|---|---|---|---|
| train | 39 | 4,143 | 1,013 | 5,156 |
| val | 9 | 974 | 236 | 1,210 |
| test | 9 | 959 | 261 | 1,220 |

Principle to state: *frames of one person are near-duplicates; an image-level random split leaks identity and inflates every metric.*

**Binary PAD model (`pad/train.py`).** MobileNetV3-Small, ImageNet-pretrained, **`features[:7]` frozen** (1.38M trainable params), input 160×160, batch 32, **AdamW lr 3e-4**, weight decay 1e-4, **class-weighted CrossEntropy** (real:spoof ≈ 4:1 → weights `n/(2·n_class)`), cosine LR schedule, augmentation = RandomResizedCrop(160, scale 0.75–1.0) + horizontal flip (val: plain resize). **Early stopping on validation ACER**, patience 6 → best epoch 8, val ACER 0.0021. ResNet-18 variant (stem+layer1/2 frozen) trained identically as backbone ablation.

Why freeze + small input? Laptop-friendly spec and overfitting control: pretrained low-level features (edges/textures) transfer; with only 1,510 spoof frames, training everything invites memorisation. Why class weights? Unweighted loss biases toward the majority "real" — exactly the dangerous direction (raises APCER).

**Results.** SIW test: accuracy **0.9893**, APCER **0.0498**, BPCER **0.0000**, **ACER 0.0249**, AUC 1.0000; confusion `[[959,0],[13,248]]`; all 14 missed spoof frames are the `f2=3` subtype (12 from one subject). Threshold calibrated on val (0.5584) → test ACER 0.0287, *worse* than 0.5 → keep 0.5 (a calibration-overfitting lesson). **External check — the honest failure:** YuNet crops (threshold 0.4; 0.6 missed printed faces entirely — measured) from Axon videos scored by the SIW model: screen APCER **0.9913** (0/5 videos mostly flagged), print APCER **0.9165** (0/15). The app's own liveness CNN also accepts most screen videos. **Verdict: not deployable as a gate** — advisory signal behind liveness + human review.

**Diagnosis experiments.** (i) *Leave-one-video-out adaptation:* train on SIW + other 4 screen videos, test held-out one → mean screen APCER 0.4316 (MobileNet) / 0.3510 (ResNet-18), swinging 4%–84% per fold → architecture *can* learn screen cues; the gap is **data coverage**, but 5 videos don't generalise across capture setups. (ii) *Display-capture augmentation* (JPEG/downscale/blur/grayscale): ACER 0.0479 (worse) and still 0% screen frames flagged → augmentation ≠ domain data. (iii) *Multi-seed/resolution study* (3 seeds): MobileNetV3 at 224px ensembled reaches screen APCER 0.028 in LOVO — reported with the caveat that configs were compared on the same 5 videos, so optimistic.

**Medium + 3-class models.** Print-vs-screen (`train_medium.py`, video-grouped 5-fold CV, 1,718 frames): frame accuracy **0.8935** (majority baseline 0.7881), print recall 0.9658, screen recall 0.6963, **video-level 19/20**. Monolithic 3-class real/print/screen: accuracy **0.9708**, real recall 1.0000, print 0.9793, screen **0.6443** — with the caveat that real=SIW vs attacks=Axon is partly a domain shortcut. Preferred deployment shape: binary PAD decides real-vs-attack; medium head only *labels* an already-flagged attack.

# PART C — METRICS: WHAT THE NUMBERS MEAN AND HOW TO DERIVE THEM

## 8. Recognition metrics (LFW protocol)

**Protocol (`scripts/evaluate.py`):** gallery = 100 identities × 1 image; probes = 196 genuine (same person, different photo) + 80 impostor (person not in gallery). Same pipeline as the app (YOLO @1280 → pad → liveness → FaceNet → cosine/threshold/margin).

| Metric | Value | Derivation / reading |
|---|---|---|
| EER | **0.0630** @ threshold 0.5308 | FAR ≈ FRR crossing point |
| FAR @0.60 | **0.000** (0/80) | impostors accepted ÷ impostors |
| FRR @0.60 | **0.0899** | genuine rejected ÷ genuine |
| Ident. correct/wrong/rejected/ambiguous | 171 / 0 / 17 / 1 | wrong = accepted as a *different* enrolled person |
| Precision / Recall / F1 | **1.000 / 0.905 / 0.950** | P = TP/(TP+FP) = 171/171; R = 171/(171+17+1) |
| Latency | mean **595 ms**, p95 800 ms (CPU, 1280px) | per image, end-to-end pipeline |

Definitions to state unprompted: **FAR** (false accept rate) = impostors accepted / all impostors — the security error. **FRR** (false reject rate) = genuine rejected / all genuine — the usability error. **EER** = threshold where they balance. **ROC** sweeps threshold plotting TPR vs FPR; **DET** plots FRR vs FAR (log axes, biometric convention) — same curve family, DET emphasises the low-error region we operate in. Closed-set identification (must pick someone) vs our **open-set** setting (may say "unknown"): open-set is the honest one for a classroom with visitors.

## 9. Detection, liveness and PAD metrics

### 9.1 Detector recall (4K classroom photos, 5 annotated images, 94 faces)

| imgsz | detected | recall | latency/photo |
|---|---|---|---|
| 640 (default) | 34/94 | 0.362 | 274 ms |
| 960 | 67/94 | 0.713 | 186 ms |
| **1280 (deployed)** | **72/94** | **0.766** | 181 ms |

Caveat to volunteer: count-based recall (detections vs annotated boxes), **not** IoU-matched — duplicates/misplaced boxes could overstate it. Fine-tuned detector numbers use proper mAP: mAP50 = mean AP at IoU ≥ 0.50; mAP50-95 averages IoU thresholds 0.50→0.95 (stricter localisation). IoU = intersection ÷ union of predicted and true boxes.

### 9.2 Liveness metrics (ISO PAD vocabulary — use these exact terms)

- **Bona fide** = genuine live presentation. **APCER** = attacks accepted as live ÷ all attacks (security failure). **BPCER** = bona fide rejected ÷ all bona fide (usability failure). **ACER** = (APCER + BPCER)/2. Never swap APCER/BPCER.
- App liveness on CASIA print attacks: texture APCER **1.000** @0.5 (useless); CNN APCER **0.300 @0.5 / 0.150 @0.7**, BPCER(LFW) 0.010/0.026, BPCER(webcam reals) 0.089/0.200. Threshold is a *policy* knob trading fraud against teacher workload.
- PAD extension: SIW test APCER 0.0498 (13/261), BPCER 0.0000 (0/959), ACER **0.0249**; external Axon APCER 0.9913 screen / 0.9165 print → not deployable. Accuracy alone would hide class imbalance (predicting all-real scores 78.6% on SIW test) — that is why ACER/AUC are reported.

# PART D — LECTURE THEORY THE EXAMINER MAY DRILL INTO

## 10. Concept Q&A (short, precise answers)

**"Is this machine learning or deep learning?"** Both layers: classical ML ideas (features, thresholds, metrics, train/val/test discipline) around deep networks (YOLO, FaceNet, CNNs). The liveness texture strategy is classical hand-crafted features; the CNNs learn features. Our own contribution concentrates in the ML-systems decisions: preprocessing consistency, threshold calibration, open-set routing, evaluation honesty.

**"Why CNNs for images?"** Weight sharing + locality: the same small filter scans every position, so a texture detector learned in one corner works in any corner (translation equivariance), with far fewer parameters than a fully-connected net on pixels. Stacked convs build hierarchy: edges → textures → parts → faces/spoof traces. Pooling gives local translation tolerance and shrinks compute.

**"ReLU / BatchNorm / Dropout / Sigmoid — one line each?"** ReLU `max(0,x)`: cheap non-linearity, avoids vanishing gradients. BatchNorm: normalises activations per batch → stable training, faster convergence. Dropout(0.3): randomly zeros activations in training → regularisation against co-adaptation; off at inference (`model.eval()`). Sigmoid: squashes to P(real) ∈ (0,1) for our binary output; BCE loss then penalises confident wrongness. Multi-class PAD medium heads use softmax + CrossEntropy instead (probabilities over mutually exclusive classes).

**"BCE vs CrossEntropy here?"** App liveness CNN: single sigmoid output, label real=1/spoof=0 → **BCELoss**. PAD binary model: 2-logit softmax-style head → **CrossEntropyLoss** (class-weighted). Same maths family ([−log p of true class]), different head parameterisation.

**"Overfitting — where would it bite, and what did you do?"** Three places: (1) liveness CNN — subject-disjoint validation, augmentation (flip/brightness), dropout, BN; (2) PAD — frozen pretrained stem, small 160px input, early stopping on val ACER, class weights; (3) threshold calibration — calibrated 0.5584 on val *hurt* test ACER (0.0287 vs 0.0249): calibrating on small val sets overfits too, so we kept 0.5. General principle: test set touched once, split by subject/video, never by frame.

**"Train/val/test — what is each for?"** Train: fit weights. Val: choose hyperparameters/checkpoint/threshold (early stopping, epoch ablation). Test: final unbiased estimate, touched after decisions freeze. Leakage = any information flowing from test (or future) into training decisions — identity leakage via frame-level splits is the canonical example in this project.

**"Why transfer learning / freezing?"** Pretrained filters already encode edges/textures/parts from orders-of-magnitude more data. Freezing early layers keeps that knowledge, cuts trainable parameters (PAD: 1.38M), speeds training (~3 s/epoch GPU), and reduces overfitting on small attack sets. Fine-tuning later layers adapts the top to our task.

**"Embeddings vs classifier — why not train a 5-way softmax for our 5 volunteers?"** A softmax head only knows its training identities (closed-set) and would need retraining per new student; embeddings put *any* person in a metric space where "close = same person" generalises to unseen identities — exactly open-set attendance. Cost: we must choose threshold/margin ourselves (hence the LFW calibration).

**"One-stage vs two-stage detection?"** YOLO (one-stage) predicts boxes+classes in one pass — fast enough for whole-class photos on CPU. Two-stage (e.g. Faster R-CNN style propose-then-classify) can be more accurate per-box but slower; for tight face crops at classroom scale, one-stage recall at 1280 was the pragmatic measured choice. MTCNN alignment is a separate cascaded CNN — proposals → refinement → landmarks.

**"Domain shift / distribution shift — your PAD story in one line?"** SIW-trained PAD sees different cameras/subjects/presentation media in Axon phone captures; metrics collapse (APCER 0.05 → 0.99) while architecture stays fixed — LOVO adaptation proves data coverage, not capacity, is the binding constraint. Domain randomisation (augmentation) did not substitute for domain data.

**"Class imbalance handling?"** Options: class-weighted loss (PAD: weights ∝ 1/class count), resampling, threshold policy, and *reporting* imbalance-proof metrics (APCER/BPCER/ACER, per-class recall, majority baselines: medium classifier 0.8935 vs 0.7881 majority). We used weighted loss + honest metrics.

**"What is a threshold, really — why not 0.5 everywhere?"** A score is a ranking, not a decision. The operating point converts scores to actions and encodes costs: attendance costs (false accept = fraud marked present; false reject = teacher clicks confirm). Hence recognition 0.60 (above EER 0.5308: zero measured impostor accepts), liveness CNN 0.50, detector 0.50 — each justified by its own sweep (results.md tables), none defaulted blindly.

**"Can the AI mark attendance by itself with no human?"** By design, no: ambiguous/spoof/unknown always route to review; teacher manual override exists; audit log records who/what decided. The system is *AI proposes with confidence, human disposes* — for a university attendance record that is a feature, and examiners reward saying so.

## 11. Rapid-fire viva Q&A bank (AI-focused — answer out loud tonight)

1. **"Trace one face from photo to marked present."** §1 diagram + §3–§6: decode/bound → YOLO @1280 (box+conf ≥0.5) → 20% crop → liveness CNN P(real)≥0.5 (else review, never embedded) → 40% crop → MTCNN align 160×160 → FaceNet 512-d unit vector → cosine vs all templates, per-student best → ≥0.60 and gap ≥0.08 and enrolled-in-class → best-across-photos → INSERT present (UNIQUE guard) → SessionSummary + preview.
2. **"Trace one *enrolled* face."** Upload → decode → detect → largest face → same `embed_face` → encrypt (Fernet) → `face_templates` row (dim 512, quality=detector conf) → gallery cache invalidated → raw photo discarded.
3. **"What exactly is stored about a student?"** Identity metadata + encrypted 512-d embeddings. No raw enrollment photos; only flagged crops on disk (§6.3). DB/key gitignored; repo public scan found no secrets.
4. **"Why cosine similarity?"** Unit-normalised embeddings → angle = identity distance; magnitude (lighting/contrast scale) factored out. Code: `dot/(||a||·||b||)`.
5. **"Why not Euclidean distance?"** On unit vectors they are monotonically related (dist² = 2−2cos), so cosine is fine and standard; threshold calibrated in cosine units (EER 0.5308). Honest answer beats dogma.
6. **"What if two enrolled students look alike?"** Margin 0.08: near-tie → ambiguous → review queue with both scores recorded. Per-student aggregation prevents one student's own templates faking ambiguity.
7. **"A stranger walks past — what happens?"** Best cosine < 0.60 → unknown → review crop; not marked, not forced to nearest name (open-set).
8. **"A student from another class is in the photo?"** Matched (≥0.60, margin ok) but not in this class roster → `not_enrolled` in preview only; no attendance row, no review row. Teacher sees it and can manually mark *only if* they first enroll them in the class (422 guard).
9. **"Student holds up their printed photo?"** Liveness gate first: texture useless (APCER 1.0) but CNN rejects 70% of print attacks @0.5 (APCER 0.300) → spoof → review, **never embedded**, so even a perfect FaceNet match cannot occur. Screen replay is the admitted weak spot: app CNN accepts most Axon screen videos; PAD extension also fails externally (0.9913) → human review is the real control; say this before being asked.
10. **"Why does liveness run before embedding — order matters?"** Security (spoof never becomes a probe vector) and compute (skip expensive embedding on rejects). Also conceptual: *presence* before *identity*.
11. **"Why two liveness strategies?"** Assignment requires ≥2 compared with evidence; also defence-in-depth narrative: interpretable classical baseline (fails, measured) vs learned CNN (works better, measured) — evidence chose the CNN as primary, texture remains fallback if weights absent.
12. **"Explain LBP entropy in one breath."** Encode each pixel by which of its 8 neighbours are brighter → 256-pattern histogram → Shannon entropy; skin texture is rich (high entropy), print/screen flatter.
13. **"Why 80×80 for liveness but 160×160 for recognition?"** Different tasks/costs: spoof texture cues survive at 80px and the gate must be ~free (0.58 ms); identity embedding needs landmark-accurate 160px alignment (FaceNet's expected input).
14. **"Why pad crops at all?"** 20% for liveness context; 40% + MTCNN margin 32 because tight crops clip chin/forehead and alignment fails — measured preprocessing detail, consistent between enrollment and attendance (`embed_face` shared).
15. **"What is FaceNet outputting — a name?"** No: 512 unit-normalised numbers; identity emerges from comparing vectors. New student = add templates, zero retraining.
16. **"How good is recognition — one breath?"** LFW 100 identities: EER 0.0630, FAR 0/80 at 0.60, precision 1.000, recall 0.905, F1 0.950; 595 ms/image CPU @1280.
17. **"Is 0.60 threshold cherry-picked?"** It sits above measured EER (0.5308) by policy: attendance prices false-accepts (fraud) far above false-rejects (review click). ROC/DET curves in `reports/roc.png` show the full sweep — quote the sweep, not just the point.
18. **"Latency for a 40-student class?"** Per-image pipeline 595 ms mean measured; detector batches a whole photo (~181 ms @1280) and liveness is 0.58 ms/face. Full 40-face end-to-end timing is **not yet measured** — say that, give the per-component numbers, propose the benchmark.
19. **"CPU or GPU at runtime?"** CPU (demo laptop); GPU box was training-only (liveness ablations partly, PAD fully, detector fine-tune attempted). Code auto-selects CUDA if present — same weights, same results either way.
20. **"What breaks first at scale?"** Back-row/occluded detection recall (0.766), cross-domain screen replay, single-node SQLite, preview payload size. Roadmap: tiling detection, multi-device attack data collection, auth on by default, Postgres if multi-server.
21. **"Your fine-tuned detector got 0.919 mAP — why isn't it in the app?"** Body boxes ≠ face boxes (§7.3). Also GPU training failed (CUDA errors), CPU succeeded — engineering honesty story.
22. **"Define APCER/BPCER/ACER and give your PAD numbers."** §9.2. SIW test: 0.0498 / 0.0000 / **0.0249** — and external screen/print 0.9913/0.9165, hence not deployable.
23. **"Why subject-wise splits — can't you just shuffle images?"** Near-duplicate frames leak identity; Kaggle's own SIW splits leaked (discarded). Ours: 39/9/9 subjects, zero overlap. Same for liveness (CASIA train/test subjects) and medium classifier (video-grouped folds).
24. **"Why freeze MobileNet layers / use MobileNetV3-Small?"** Transfer + compute + overfitting control on 1,510 spoof frames; 160px input per spec; ResNet-18 ablation agreed (better LOVO, still not deployable) → failure is data, not backbone.
25. **"Why class-weighted loss?"** Real:spoof ≈ 4:1; unweighted optimum drifts to "always real" = maximal APCER. Weights `n/(2·n_class)`.
26. **"Early stopping on what — and why?"** Validation **ACER** (not accuracy/loss): stops at the balanced-error optimum (epoch 8, val ACER 0.0021), patience 6. Checkpoint saved is the best-ACER epoch, not the last.
27. **"Did threshold calibration help PAD?"** No — val-chosen 0.5584 gave worse test ACER (0.0287 > 0.0249); kept 0.5. Calibration sets are small; another overfitting lesson.
28. **"Print vs screen — how, and how well?"** Folder-documented labels only (never guessed SIW's undocumented field); video-grouped CV: frame acc 0.8935, video-level 19/20, screen recall weakest 0.6963.
29. **"Why is screen replay hardest everywhere?"** Phone/monitor replays reproduce face texture/richness well at capture distance and add screen-specific cues our training domains barely contain (5 sample videos). LOVO shows learnable with in-domain videos; generalisation needs multi-device data.
30. **"Where is data stored / privacy?"** Encrypted embeddings in SQLite; key outside DB (0600 file/env), gitignored; raw photos in-memory only; flagged crops purged (30-day retention) and erased on student deletion; consent from all 5 volunteers; honest gap: `consented_at` is metadata, not code-enforced. LAN/demo only unless `ATT_ADMIN_API_KEY` set (default off — volunteer this).
31. **"Fairness results?"** Appearance robustness checked qualitatively (cap/moustache/beard, no numeric rates claimed — no scored dataset saved). Demographic fairness **not measured**: no gender/age labels, 5 identities too few, LFW unlabelled. Future: FairFace/UTKFace-scale labelled eval. Never invent subgroup numbers.
32. **"Only 5 volunteers — too small to mean anything?"** For recognition scale we lean on LFW (100 identities, 13,233 images) + CASIA for liveness + SIW/Axon for PAD; the 5 consented volunteers (43 photos, 34 templates) validate the *deployment* path end-to-end. Limitation stated in report, not hidden.
33. **"Mock mode — is that cheating?"** No: deterministic hash-seeded embeddings exist so API/UI plumbing tests without heavy models; clearly labelled, health endpoint exposes it, `ATT_PIPELINE_MODE=real` disables fallback. Demo check: health must read yolo-face + facenet-vggface2.
34. **"What if the teacher disagrees with the AI?"** Manual mark/unmark (class-filtered dropdown on Records + per-absent-student button on Mark page), review confirm/dismiss, single-record delete — all audited, status column (`manual`/`confirmed`) preserves provenance.
35. **"How do you know the code works — tests?"** Backend unit tests 6 passed; PAD tests 5 passed (split leakage/determinism, metrics); end-to-end smoke test (create→enroll→session→records→manual→CSV→erasure) ALL CHECKS PASSED in real mode.
36. **"Explain your partner's part."** Both members must be able to do Q1–Q35 regardless of who built what. Appendix B % = who *built* it, never who may *know* it. Rehearse cross-questions tonight.

## 12. Ready-made spoken answers

### 12.1 The 2-minute AI walkthrough (memorise the skeleton)

> "Data comes in as phone photos through multipart upload; we decode, cap pixels at 25 megapixels and 2560×2560, and keep only an in-memory RGB array. YOLO-face at 1280 input returns face boxes above 0.5 confidence — we measured 640 missing two-thirds of a 4K class photo, so 1280 at recall 0.766. Each face gets a 20%-padded crop for liveness: a texture score (LBP entropy + FFT energy) and our trained 80×80 CNN; the CNN decides at 0.5 — texture alone accepts 100% of print attacks, the CNN cuts that to 30% at 0.5, 15% at 0.7, and spoof-suspects never reach the recognizer. Live faces get a 40%-padded crop, MTCNN alignment to 160×160 using facial landmarks, then pretrained FaceNet produces a 512-d unit embedding. Templates enrolled the same way are stored Fernet-encrypted. Matching is cosine against every template, best-per-student first, then threshold 0.60 — zero of 80 LFW impostors accepted, EER 6.3% — plus margin 0.08 so look-alike ties go to a human. Matches in-class are marked once per student per day (database UNIQUE constraint), strangers and not-in-class faces are never guessed, spoofs and ambiguities land in a review queue with the face crop. Data goes out as marked/already/absent lists with annotated previews, attendance rows, CSV export, and an audit trail for every teacher override."

### 12.2 The 30-second PAD honesty answer

> "In-domain, subject-disjoint, our MobileNetV3 PAD reaches 2.49% ACER on SIW. On phone-captured external attacks it accepts 99% of screen replays — leave-one-video-out shows the architecture can learn screen cues when given those videos, so the gap is attack-data coverage, not the model. Verdict: advisory signal behind liveness and human review, not a deployable gate. We would rather report that than ship a demo-pleasing number."

### 12.3 If caught on anything unmeasured

> "We didn't measure that — here's the closest measured proxy [cite §11], why it doesn't fully answer your question, and the experiment I would run: [one sentence design]."

## 13. Numbers cheat-sheet (quote only these)

| Quantity | Value |
|---|---|
| Recognition EER (LFW) | 0.0630 @ thr 0.5308 · FAR@0.60 = 0 (0/80) · FRR@0.60 = 0.0899 · P/R/F1 = 1.000/0.905/0.950 |
| Latency | 595 ms/image mean CPU (1280px), p95 800 ms · detector ~181 ms/photo @1280 · liveness CNN 0.58 ms/face |
| Detector recall (4K, 94 faces) | 640→0.362 · 960→0.713 · **1280→0.766** |
| Fine-tuned detector (body boxes, experiment) | mAP50 **0.9188** · mAP50-95 0.6542 |
| App liveness (CASIA print) | Texture APCER **1.000** @0.5 · CNN APCER 0.300 @0.5, 0.150 @0.7 · BPCER webcam 0.089 @0.5 |
| PAD SIW test | Acc 0.9893 · APCER 0.0498 · BPCER 0 · **ACER 0.0249** · AUC 1.0 |
| PAD external (Axon) | Screen APCER **0.9913** · Print **0.9165** → not deployable |
| LOVO adaptation (single-seed, 160px) | Screen APCER MobileNet 0.4316 · ResNet-18 0.3510 |
| Medium classifier | Frame acc 0.8935 · video **19/20** · print rec 0.9658 · screen rec 0.6963 |
| 3-class model | Acc 0.9708 · real 1.0000 · print 0.9793 · screen 0.6443 |
| Own data | 5 volunteers · 43 photos · 34 templates |
| Tests | Backend 6 passed · PAD 5 passed · smoke ALL CHECKS PASSED |

## 14. Pre-demo checklist (tonight / tomorrow morning)

- [ ] Enroll Haider + Ahmad into `AI-A`; fix template drift (Ahmad 4 files→3 templates, AbdurRahman 11→10) by clear + re-enroll
- [ ] Fill Appendix B in `docs/report-draft.md` (member / % / viva) — the only blank left
- [ ] `POST /api/admin/purge` to clear old resolved review crops
- [ ] Signed consent forms collected from all 5 volunteers (paper gate; code records date only)
- [ ] Backend up on 8017; `/api/health` shows `yolo-face` + `facenet-vggface2` + liveness on (never `mock`)
- [ ] Demo order: enroll → mark session → duplicate-protection (re-upload) → manual mark an absent student → review queue → CSV → print-spoof attempt (honest expected result) → numbers from §13
- [ ] Keep this file + `docs/results.md` + `pad/REPORT.md` open during the viva; read §11–§12 tomorrow morning

**Final rule:** every claim must trace to `docs/results.md`, `pad/results/*.json`, code, or a demo you can run live. The students who pass vivas are not the ones with the biggest numbers — they are the ones whose numbers survive follow-up questions.
