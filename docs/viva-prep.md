# Viva Preparation — Smart Attendance via Face Recognition (+ PAD Extension)

**Submission:** 12 December 2026
**Group:** Mian AbdurRahman Qayyum (03-134242-039), Abdullah Akbar (03-134242-005)
**Volunteers (data subjects, consented):** Hamza, Haider Ali, Mazin Jameel, Mian AbdurRahman Qayyum, Ahmad Uneeb

> **AI-focused companion:** `docs/viva-ai-deep-dive.md` — super-detailed Q&A on how the AI runs, how data comes in, and how data goes out (tracing every tensor, threshold, training run, and output path). Read that first tomorrow.
>
> **How to use this document.** Sections 1–3 are your 10-minute read before the
> viva. Sections 4–13 are the deep material examiners probe. Section 14 is a
> Q&A bank — read the questions, answer out loud, then check the model answer.
> Section 15 is a one-page numbers cheat sheet. Section 16 is the pre-demo
> checklist. Every number here is a measured result from `docs/results.md`,
> `pad/REPORT.md` or `pad/results/` — if a number is not in those files, it is
> not claimed anywhere in this document.

---

## 1. The 60-second pitch (memorize this)

> “Manual attendance is slow and proxy marking is easy. We built a system where
> a teacher uploads 2–3 classroom photos from a phone, and the system marks
> every enrolled student it can confidently recognize — while explicitly
> *refusing to guess*: anything ambiguous, spoofed, or unknown goes to a human
> review queue instead of being marked wrong. Recognition is FaceNet embeddings
> with a measured threshold (EER 6.3% on LFW, zero impostor accepts at our
> operating point). A liveness gate — texture analysis plus a small CNN —
> rejects printed-photo attacks. As an extension we trained an anti-spoofing
> classifier that reaches 2.49% ACER in-domain, but our own external tests show
> it does not yet transfer to phone-captured attacks, so we report it honestly
> as *not deployable* rather than overselling it.”

That paragraph contains the whole project: problem, solution, safety design,
measured results, and honesty. Everything below is expansion of its sentences.

---

## 2. Problem and objectives

**Problem.** Roll calls are slow, error-prone, and easy to fake (proxy
attendance — one student answering for another). A camera-based system removes
the physical proxy step, but introduces a new attack: presenting a *photo* of
a student instead of the student. So the system must do three jobs, not one:

1. **Detect** every face in a classroom photo (multi-face, small, occluded).
2. **Recognize** each face against enrolled students — and reject unknowns.
3. **Reject spoofs** — printed photos, phone screens, replays must not be
   accepted as the person.

**Formal task.** Given a batch of 2–3 classroom photos and an enrolled roster,
produce for each enrolled student a decision ∈ {present, absent, flagged},
where “flagged” means “a human must look at this” (low-confidence match,
possible spoof, or recognized person not in this class).

**Design principle to state out loud:** *the system never guesses.* A wrong
mark is worse than a review item. This principle explains the margin, the
threshold, the review queue, and the manual override — examiners reward it
because it shows you thought about failure modes, not just accuracy.

---

## 3. One-face walkthrough (the answer to “walk me through one face”)

1. Teacher uploads 2–3 photos on the **Mark** page, selects the class.
2. Backend bounds the image (max 25 MP, resized to at most 2560×2560) so a
   huge photo cannot exhaust CPU/memory.
3. **Detection:** YOLO-face runs at input size **1280** (see §7.3 for why 640
   was not enough) and returns face boxes with confidences.
4. For each detected face, a padded crop is taken (padding matters: tight
   crops break the aligner; see §7.1).
5. **Liveness gate:** the crop is scored by the texture strategy and the CNN
   strategy (see §9). A face judged spoof-like is **not** matched at all — it
   is written to the review queue with its crop and scores.
6. **Embedding:** the crop is aligned and passed through FaceNet (VGGFace2
   backbone) producing a **512-dimensional** vector.
7. **Matching:** cosine similarity against every stored template of every
   active student; best and second-best scores are kept.
8. **Decision:**
   - best ≥ threshold (0.60) **and** best − second ≥ margin (0.08) → identity accepted;
   - the student is in the selected class → **marked present** (duplicates blocked:
     re-uploading the same photo returns “already marked”);
   - recognized but **not enrolled in this class** → flagged to review, not marked;
   - best below threshold, or margin too small (ambiguous) → review queue;
   - no template match at all → ignored/unknown, never guessed.
9. **Session result** returns marked / absent / flagged lists plus annotated
   previews. A teacher can afterwards **manually mark/unmark** anyone, delete a
   single record, resolve review items (confirm identity or dismiss), and
   **export CSV**. Every action is written to the audit log.

If you can say those nine steps in order, no examiner question about “how does
it work” can hurt you.

---

## 4. Architecture

```
Phone browser ──► React UI (5 pages) ──► FastAPI backend ──► Pipeline ──► SQLite
                                                              │  detection (YOLO-face, 1280px)
                                                              │  liveness (texture + CNN)
                                                              │  embedding (MTCNN align + FaceNet 512-d)
                                                              │  matcher (cosine + threshold + margin)
                                                              └─► review queue for anything unsafe
```

| Layer | Choice | Why (examinable reason) |
|---|---|---|
| Frontend | React (Vite build served by FastAPI) | Fast to build 5 pages; file-upload (`capture="environment"`) works on phones over plain HTTP — live `getUserMedia` needs HTTPS, so we deliberately used file input |
| Backend | FastAPI | Typed schemas, automatic OpenAPI docs at `/openapi.json`, easy multipart uploads |
| Storage | SQLite | Zero-admin, single-file deployment for a classroom demo; integrity verified (`integrity_check = ok`, no FK violations). Trade-off to admit: not for multi-server scale |
| Templates | Encrypted-at-rest blobs (`app/crypto.py`, key in `data/secret.key`, gitignored) | Embeddings are biometric data; a copied DB alone must not be usable |
| Serving | Backend serves the built frontend (`frontend/dist`) on port **8017** (8000 is used by another project on this laptop) | One process, one port, demo-friendly |

**Repo map (know where things live):**

- `backend/app/main.py` — app assembly, SPA serving with path-traversal guard
- `backend/app/config.py` — thresholds, model paths, detector size (all env-tunable)
- `backend/app/db.py`, `crypto.py`, `imaging.py` (image bounds), `deps.py` (admin-key guard), `schemas.py`
- `backend/app/pipeline/` — `detector.py` (YOLO), `embedder.py` (MTCNN+FaceNet), `matcher.py` (cosine/threshold/margin), `liveness.py` (texture + CNN), `engine.py` (orchestrates)
- `backend/app/routers/` — `students.py`, `classes.py`, `attendance.py`, `admin.py`
- `backend/scripts/` — `evaluate.py`, `liveness_sweep.py`, `det_resolution.py`, `train_liveness.py`, `prep_casia.py`, `prep_lfw.py`, `plot_roc.py`, `smoke_test.py`
- `frontend/src/pages/` — Upload(Mark), Classes, Students, Review, Records
- `pad/` — the PAD extension (own scripts, `REPORT.md`, `results/`); standalone by design

---

## 5. Database schema (be able to draw this)

| Table | Columns | Purpose |
|---|---|---|
| `students` | id, name, roll_no, email, active, consented_at, created_at | roster; `consented_at` records consent date (optional metadata — see limitations) |
| `face_templates` | id, student_id (FK), vector (BLOB, encrypted), dim, quality, created_at | one row per enrollment photo embedding (dim = 512) |
| `classes` | id, name, code, created_at | e.g. `AI-A` |
| `class_enrollments` | class_id, student_id, created_at | many-to-many roster per class — attendance only marks *this* class’s students |
| `attendance` | id, student_id, course (class code), session_date, marked_at, confidence, status | one row per mark; confidence = match score |
| `review_queue` | id, course, session_date, reason, confidence, margin, bbox, crop_path, resolved, resolution, created_at | every unsafe/ambiguous case for a human |
| `audit_log` | id, actor, action, detail, created_at | who/what changed data, when |

**Current live state (verified):** 5 students, 34 templates, 1 class (`AI-A`)
with 3 enrollments. **Demo hazard:** Haider and Ahmad are *not* enrolled in
`AI-A` yet — in a live demo they will show as “recognized but not in class”.
Enroll them before the demo, or explain it deliberately (see §16).

---

## 6. API surface (17 endpoints — know the shape, not every line)

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | pipeline status (detector, embedder, liveness, `admin_key_required`) |
| `/api/stats` | GET | dashboard counters |
| `/api/students` | GET/POST | list / add student |
| `/api/students/{id}/enroll` | POST | upload photos → templates |
| `/api/students/{id}/templates` | DELETE | clear templates (rebuild embeddings) |
| `/api/students/{id}` | DELETE | **right to erasure**: deletes student, templates, and their confirmed review crops |
| `/api/classes` | GET/POST | list / create class (code auto-generated) |
| `/api/classes/{id}` | GET/DELETE | detail / delete |
| `/api/classes/{id}/students` | POST | enroll students (unknown IDs → HTTP 422, added in audit) |
| `/api/classes/{id}/students/{sid}` | DELETE | remove one student |
| `/api/attendance/session` | POST | photos + `class_id` → routed marking |
| `/api/attendance` | GET | records by date/course |
| `/api/attendance/manual` | POST | teacher mark/unmark (mark requires enrollment → else 422) |
| `/api/attendance/{id}` | DELETE | delete one record |
| `/api/attendance/review` | GET | flagged faces |
| `/api/attendance/review/{id}/crop` | GET | flagged-face thumbnail |
| `/api/attendance/review/{id}/resolve` | POST | confirm identity / dismiss |
| `/api/attendance/export.csv` | GET | CSV export |
| `/api/admin/purge` | POST | retention cleanup (old review crops) |
| `/api/audit` | GET | audit trail |

**Auth:** optional admin key (`ATT_ADMIN_API_KEY` env, sent as `X-Admin-Key`).
When set, sensitive reads/writes return 401 without a correct key; the UI has an
“Admin key” button (localStorage) and even CSV/crop downloads go through
header-aware blob fetches. **Honest limit:** by default the key is *unset* —
anyone who can reach the server can modify data. Never expose it beyond a
trusted LAN/demo network without a key. Volunteering this before the examiner
finds it is worth marks.

---

## 7. Recognition pipeline in depth

### 7.1 Detection and cropping

- Detector: YOLO-face (`yolo26n-face` weights), input size **1280**.
- Crops are **padded** before alignment — empirically, MTCNN alignment fails on
  tight crops. Liveness uses a 20%-padded crop resized to 80×80; recognition
  alignment uses a 40%-padded crop → aligned 160×160 for FaceNet.
  *Examiner sentence:* “Padding is not cosmetic; detection boxes that clip the
  chin/forehead cause alignment failures, which we measured.”

### 7.2 Embedding and matching

- FaceNet (VGGFace2) → **512-d** unit-normalized embedding.
- Similarity = **cosine** between probe and template vectors.
  Cosine is the standard choice for normalized face embeddings: it measures
  direction (identity), ignoring magnitude (lighting/contrast scale).
- Student score = best template match for that student; overall best and
  second-best students are compared. Code detail (`matcher.py`): per-student
  aggregation happens *before* ranking, so one student’s multiple templates
  can never occupy both 1st and 2nd place and fake an “ambiguous” margin
  (there is a unit test for exactly this).
- **Threshold 0.60** and **margin 0.08** (best − second). Margin exists for
  look-alikes: two students scoring similarly means “don’t guess” → review.

### 7.3 Why detector size 1280 — the 4K classroom experiment

On 5 annotated 4K classroom photos (94 annotated faces), count-based recall:

| imgsz | detected | recall | latency/photo |
|---|---|---|---|
| 640 (ultralytics default) | 34/94 | 0.362 | 274 ms |
| 960 | 67/94 | 0.713 | 186 ms |
| **1280 (chosen)** | **72/94** | **0.766** | 181 ms |

Sentence: *“At the default 640 the detector misses two-thirds of a 4K class
photo. 1280 nearly doubles recall at no measured latency cost on this CPU, so
`DETECTOR_IMG_SIZE` defaults to 1280.”* Caveat to volunteer: this recall is
count-based (detections vs annotated boxes), not IoU-matched, so it can
overstate true recall if boxes duplicate.

### 7.4 The fine-tuned detector trap (Q3 — know it cold)

We also fine-tuned `yolov8n-face` on 515 annotated classroom images. Timeline:

- GPU training on the RTX 5060 Ti **failed repeatedly** with CUDA runtime
  errors (`GET was unable to find an engine`, `CUDA error: unknown error`) —
  across v8/v10/v26 models, AMP/cuDNN/deterministic off, batch 1–8. Diagnosis:
  torch 2.11+cu128 / Blackwell issue in ultralytics loss ops. Simple CNN
  training on the same GPU worked fine — important nuance.
- **CPU fallback worked:** 2 epochs → mAP50 0.803; +6 epochs → **mAP50 0.919**,
  mAP50-95 0.654, precision 0.809 / recall 0.925 (55-image test, 989 instances).
- **But:** that model was trained on **student body boxes**, not tight face
  boxes. The app needs tight face crops for alignment/embedding, so the app
  deliberately keeps the **pretrained face detector** as default.
  Never swap defaults without retraining on face boxes. This mismatch is
  documented in `docs/deep-audit.md` — examiners respect finding it yourself.

### 7.5 Recognition results (LFW, 100 identities)

Gallery 100 identities ×1 image; genuine probes 196; impostors 80.
Source: `reports/eval.json` via `scripts/evaluate.py`.

| Metric | Value |
|---|---|
| EER | **0.0630** (at threshold 0.5308) |
| FAR at 0.60 | **0.000** (0/80 impostors accepted) |
| FRR at 0.60 | 0.0899 |
| Identification correct/wrong/rejected/ambiguous | 171 / 0 / 17 / 1 |
| Precision / Recall / F1 | **1.000 / 0.905 / 0.950** |
| Latency per image (CPU, 1280) | mean **595 ms**, p95 800 ms |

Definitions to state: **FAR** = impostors accepted ÷ impostors; **FRR** =
genuine rejected ÷ genuine; **EER** = threshold where FAR ≈ FRR (0.5308 here).
Reading: at our operating point *nobody wrong* is accepted (precision 1.0)
and ~90% of genuine probes are recognized; the rest are rejected into review —
safer than a wrong mark. Latency is well inside a 1–2 s/person budget on CPU.
*Stale-number warning:* an older 640px run (EER 5.31%, 156 ms) appears in the
demo script — always quote the **current 1280px numbers** above.

---

## 8. Enrollment, sessions, review, erasure (operational logic)

- **Enrollment:** upload photos → detect → keep the **largest-area** face per
  photo (`students.py`: `max(dets, key=area)`) → liveness is *not* the gate
  here (supervised by teacher; enrollment is the trusted moment — say this if
  asked “can you enroll a photo?”) → embedding stored Fernet-encrypted
  (`app/crypto.py`: AES128-CBC+HMAC, key in `data/secret.key` mode 0600 or
  `ATT_ENCRYPTION_KEY` env), with the chosen face’s detection confidence as
  `quality`. Raw photos are never stored (`images_skipped` counts no-face photos). Current templates:
  Haider 3, Mazin 4, Hamza 14, Ahmad 3, AbdurRahman 10 = **34**.
  *Known drift:* photo folders hold Ahmad 4 and Abdur Rahman 11 files — two
  photos were never converted to templates. Fix = clear + re-enroll those two.
- **Session routing:** marked (in-class, confident) / flagged (spoof-like,
  ambiguous, or recognized-not-in-class) / absent (enrolled, never matched).
  Duplicates are blocked by (student, class, date) uniqueness in effect —
  re-running the same photos returns “already marked”.
- **Review queue:** stores reason, confidence, margin, bounding box, and a
  crop file. Teacher confirms (marks that student) or dismisses. Crops are
  personal data — retention purge exists (`POST /api/admin/purge`); 93 old
  crops currently sit on disk, all resolved → purge before submission.
- **Manual override:** teacher mark/unmark with audit entry; marking requires
  class enrollment (422 otherwise — added in the deep audit). Two entry points:
  (1) Records page “Manual correction” — its student dropdown is filtered to
  the selected class’s roster; (2) on the Mark page session result, every
  absent student (returned as `absent_students` with IDs) has a **Mark present**
  button right there, so the teacher fixes AI misses without switching pages.
  Covered by smoke checks: manual unmark → manual mark → unknown student 404.
- **Erasure:** deleting a student removes templates, attendance, audit detail,
  *and* review-crop files for items resolved as that student (completeness fix
  from the audit: crops were previously left behind).
- **CSV export:** date/course filtered, header-aware download (works with the
  admin key set).

---

## 9. Liveness in the main app (two strategies, compared honestly)

The assignment requires ≥2 strategies compared with evidence. Ours:

### 9.1 Texture strategy (classical, explainable)

- **LBP histogram entropy:** shuffling/quantizing to rotation-invariant local
  binary patterns; real skin has richer texture → higher entropy.
- **High-frequency FFT energy:** print dots / screen moiré shift energy to high
  frequencies.
- Score = 0.7·entropy + 0.3·high-frequency (normalized/clipped).
**App operating logic (`LivenessChecker.check`, `config.py`):** both strategies
are scored every time, but the **CNN is primary whenever its weights are
loaded** (threshold `ATT_LIVENESS_CNN_THRESHOLD`, default **0.50**); texture
is only the fallback when no CNN weights exist (threshold
`ATT_LIVENESS_TEXTURE_THRESHOLD`, default **0.35**). If `ATT_LIVENESS=0`,
everything passes with reason “liveness disabled”. Examiner sentence:
*“Texture is the safety net, CNN is the decision-maker.”*
- **Measured verdict: useless against print attacks** — APCER **1.000** at 0.5
  (accepts every print attack), BPCER 0.000. Cheap, never rejects a real face,
  but provides *no security*. Saying this plainly is a strength: it’s why the
  CNN exists.

### 9.2 CNN strategy (learned, 80×80 input)

Architecture (`build_spoof_net`, ~94k params): Conv(3→32, stride2)+BN+ReLU+
MaxPool → Conv(32→64)+BN+ReLU+MaxPool → Conv(64→128)+BN+ReLU → AdaptiveAvgPool
→ Dropout(0.3) → Linear(128→1) → Sigmoid → P(real). CPU latency ≈0.58 ms/face —
negligible next to detection/embedding. Capacity note: this larger net beat a
smaller one (APCER 0.095 vs 0.146 at 0.5 in the capacity ablation protocol).

**Training lessons (great viva stories — each is a measured mistake fixed):**

1. Trained on full frames → APCER 0.65 on face crops (train/test mismatch).
2. Retrained on **YOLO face crops** (same preprocessing as inference) → APCER
   0.12 on training-time validation.
3. Mixed **LFW real faces** into the real class → LFW BPCER 0.47 → **0.01**
   (domain coverage of “real” matters as much as attack examples).
4. Subject-disjoint train/test (CASIA train subjects vs test subjects) — no
   identity leakage, same principle as the PAD split.

### 9.3 Liveness numbers (same crops, per threshold)

| Strategy | Thr | APCER (print) | BPCER (LFW) | BPCER (webcam) |
|---|---|---|---|---|
| Texture | 0.5 | **1.000** | 0.000 | 0.000 |
| CNN | 0.3 | 0.500 | 0.000 | 0.033 |
| CNN | 0.5 | **0.300** (0.146 in 30-epoch ablation protocol) | 0.010 | 0.089 |
| CNN | 0.7 | **0.150** (0.067–0.091 ablation) | 0.026 | 0.200 |

Epoch ablation (identical protocol, n=1,782 spoof / 943 webcam / 999 LFW):
30 epochs clearly better false-reject behaviour at equal attack success; we keep
the 30-epoch model at threshold 0.5 as the balance (attendance policy: a false
reject costs a manual check; a false accept is a successful fraud).
**Domain lesson:** BPCER is ~10× higher on webcam-quality faces than clean LFW
— thresholds must be calibrated on the deployment camera. That sentence answers
“why not just use 0.7?”.

---

## 10. PAD extension — the spoofing project in full

Separate pipeline in `pad/`, trained on the GPU box (RTX 5060 Ti, torch
2.11.0+cu128, ~3 s/epoch). Full write-up: `pad/REPORT.md`.

### 10.1 Datasets — what the downloads actually contained

| Dataset | Advertised | Public download (verified by file listing) |
|---|---|---|
| `axondata/liveness-detection-real-and-display-attacks-5k` | 5,000+ display attacks | **sample only:** 5 real JPGs + 5 screen videos (0.16 GB) |
| `axondata/photo-print-attacks-dataset-1k-individuals` | 7,000+ print attacks | **sample only:** 15 print videos (1.15 GB, downloaded with approval) |
| `nagatoyuki1218/anti-spoofing-siw-dataset` | SiW database | 7,586 frames, real+spoof, **57 subjects** (0.29 GB) |

Key consequences: (a) no subject IDs in Axon samples → split unit = *video*;
(b) SiW spoof filenames contain an **undocumented medium field** (values 2/3)
→ treated as one `spoof` class; guessing “print vs screen” from it would be
fabrication. The documented print/screen labels come from the Axon folder
names, used for the medium classifier.

### 10.2 SIW audit (`pad/audit.py`)

7,586 RGB JPGs, 0 unreadable, 0 duplicate hashes; 6,076 real / 1,510 spoof;
only **12 of 57 subjects** have spoof frames; resolutions 321–462 px, already
tight face crops (no extra detection needed). **The Kaggle-provided
train/val/test splits leak subjects** (4 shared test↔val) — discarded.

### 10.3 Subject-wise split (`pad/prepare.py`, seed 42, 70/15/15, zero overlap)

| Split | Subjects | Real | Spoof | Total |
|---|---|---|---|---|
| train | 39 | 4143 | 1013 | 5156 |
| val | 9 | 974 | 236 | 1210 |
| test | 9 | 959 | 261 | 1220 |

Stratified so spoof-bearing subjects appear in every split (8/2/2). Principle
to state: *split by subject, never by image — frames of one person are
near-duplicates, so image-level splits leak identity and inflate metrics.*

### 10.4 Binary PAD model (`pad/train.py`)

MobileNetV3-Small, ImageNet-pretrained, `features[:7]` frozen (1.38M trainable
params), 160×160, batch 32, AdamW lr 3e-4, class-weighted CE (real:spoof ≈
4:1), cosine LR schedule, early stopping on **validation ACER** (patience 6).
Best epoch 8, val ACER 0.0021. ResNet-18 variant exists (`--backbone resnet18`,
stem+layer1/2 frozen) for comparison.

### 10.5 SIW test results (the 2.49% — and its exact limits)

| Metric | Value |
|---|---|
| Accuracy | 0.9893 |
| Real P/R/F1 | 0.9866 / 1.0000 / 0.9933 (n=959) |
| Spoof P/R/F1 | 1.0000 / 0.9502 / 0.9745 (n=261) |
| APCER / BPCER / ACER | **0.0498 / 0.0000 / 0.0249** |
| ROC AUC / EER | 1.0000 / 0.0005 |

Confusion (true→pred): `[[959,0],[13,248]]`.
Definitions: **APCER** = attacks accepted ÷ attacks (a spoof scored real);
**BPCER** = bona-fide rejected ÷ bona-fide; **ACER** = (APCER+BPCER)/2.
Error anatomy: **all 14 missed spoof frames are the `f2=3` (replay-like)
subtype**, 12 of them one subject; real-frame mean scores ≤0.0002 for every
test subject. Threshold calibrated on val (0.5584) → test ACER 0.0287, slightly
*worse* than 0.5, so 0.5 is kept. Caveats: test spoof = only 2 subjects;
frame correlation makes frame-level metrics optimistic.

### 10.6 External check — where it fails (the honest headline)

YuNet face crops (score ≥0.4; 0.6 missed printed faces entirely — measured)
from Axon videos, scored by the SIW model:

| Medium | Frames | APCER @0.5 | Videos mostly flagged |
|---|---|---|---|
| Screen replay | 461 | **0.9913** | 0/5 |
| Print attack | 1,257 | **0.9165** | 0/15 |

The app’s own liveness CNN also accepts most screen videos (only 1/5 fully
flagged; frame-flagged rates 0–28% except one video at 100%). Neither model
solves phone-captured replay. **Verdict: NOT deployable as a gate** — advisory
signal only, behind the existing liveness + human review.

### 10.7 Why it fails — the adaptation experiment (`pad/adapt_screen.py`)

Leave-one-video-out: train on SIW + other 4 screen videos, test on the held-out
one → mean screen APCER **0.4316** (MobileNetV3) / **0.3510** (ResNet-18), SIW
test ACER stays 0.032/0.012, 0/5 videos fully flagged, per-fold swing 4%–84%.
Conclusion to state: *“The architecture can learn screen cues — the failure is
data coverage (5 videos, sample-only release), not the model. But 5 videos do
not generalize across capture setups, so deployable needs real multi-device
attack data.”* Display-capture augmentation (JPEG/downscale/blur/grayscale)
did **not** fix it (ACER 0.0479, still 0% screen frames flagged) — domain
randomization ≠ domain data.

### 10.8 Medium classifier + 3-class model (the requested classes, delivered)

- **Print vs screen** (`pad/train_medium.py`): video-grouped 5-fold CV
  (1,718 frames): frame accuracy **0.8935** (majority baseline 0.7881), print
  recall 0.9658, screen recall 0.6963, **video-level 19/20 correct**.
- **3-class real/print/screen** (`pad/train_three_class.py`): accuracy
  **0.9708**, real recall 1.0000, print 0.9793, screen **0.6443**; confusion
  `[[4795,0,0],[10,1231,16],[116,48,297]]`. Caveat: real=SIW vs attacks=Axon is
  partly a domain shortcut; screen is the weak class everywhere (116 called real).
- Preferred deployment shape: binary PAD decides real-vs-attack; medium head
  *labels* an already-flagged attack. Each head evaluated on its own honest split.

---

## 11. Ethics, privacy, fairness — exact position

- **Consent:** all 5 volunteers consented; consent form `docs/consent-form.md`
  covers purpose, classroom-condition photos, retention, withdrawal/deletion.
  Photos captured by phone camera; sessions = enrollment + classroom tests.
  *Honest gap:* `consented_at` is optional metadata — code does not block
  enrollment without it; signatures/process are the human gate. Say so before
  being asked.
- **Fairness vs robustness (don’t conflate):**
  - *Appearance robustness (checked, qualitative):* with/without cap, moustache,
    beard across different volunteers — manually checked; no numeric
    per-condition rates claimed (no scored dataset saved).
  - *Demographic fairness (not measured):* no gender/age labels recorded; 5
    identities → 1–3 per group → meaningless. LFW has no labels either. Future
    work: FairFace/UTKFace-scale labelled evaluation.
- **Data minimization:** embeddings only (encrypted), raw photos processed in
  memory; review crops are the exception → purge endpoint + erasure deletes them.
- **Demo-network warning:** admin key off by default; LAN/demo use only unless
  `ATT_ADMIN_API_KEY` is set.

## 12. Threat model (one line each — examiners ask “what attacks?”)

| Threat | Likelihood | Impact | Mitigation in system |
|---|---|---|---|
| Printed-photo presentation | High | High | CNN liveness gate + review queue |
| Phone-screen replay | High | High | PAD extension tested — **currently weak externally**; human review is the real control |
| Proxy attendance (person present for another) | Medium | High | Face match itself; margin → review |
| Enrollment fraud (enrolling someone else’s photos) | Medium | High | Consent + supervised enrollment by teacher |
| Database theft | Low | High | Encrypted templates, gitignored key, erasure |
| Insider misuse / tampering | Low | Medium | Audit log, manual-override trail, optional admin key |
| Mask/disguise | Low | Medium | Low-confidence → flagged, not guessed |

## 13. Engineering quality (evidence examiners can verify live)

- **Unit tests:** backend 6 passed (`backend/tests/`); PAD 5 passed
  (`pad/test_pad.py`: split leakage/determinism, metric functions).
- **End-to-end smoke test:** `backend/scripts/smoke_test.py` — real-mode:
  student → class → roster enrollment → face enrollment → session marks →
  records → CSV → erasure → class cleanup: **ALL CHECKS PASSED**.
- **Deep audit (9 fixes, committed `150096e`):** SPA path-traversal hole;
  enrollment/manual/review validation (422s instead of silent skips/500s);
  erasure actually deletes review crops; image pixel caps; admin-key support
  end-to-end in UI (verified 401/401/200); smoke test modernized.
- **VCS discipline:** data/models/DB/keys gitignored (verified: no tracked
  secrets); measured results committed as JSON+plots in `pad/results/`.
- **Known issues list is public** in `docs/deep-audit.md` — template drift,
  3/5 roster enrollment, 93 resolved crops to purge, legacy course strings.

---

## 14. Viva Q&A bank (model answers — learn the first sentence of each)

**System basics**
1. *“Why FaceNet?”* — 512-d embeddings trained for face identity (VGGFace2);
   cosine matching with threshold/margin gives us FAR/FRR operating points we
   can measure (EER 6.3%). Alternatives (eigenfaces/hand-crafted) don’t scale
   to pose/lighting variation in classroom photos.
2. *“Why cosine, not Euclidean?”* — Embeddings are normalized; cosine measures
   angular identity distance, insensitive to magnitude changes from lighting.
3. *“Why threshold 0.60 / margin 0.08?”* — Measured: FAR 0 at 0.60 (0/80
   impostors), FRR 0.09, F1 0.95; margin 0.08 routes look-alike ambiguity to
   humans instead of guessing.
4. *“Why 1280 detector size?”* — 640px misses 64% of faces in 4K photos;
   1280 → recall 0.766 at equal latency (595 ms/image CPU). Numbers in §7.3.
5. *“Your fine-tuned detector hits mAP 0.919 — why not use it?”* — It detects
   student *bodies*; app needs tight *face* crops. Different task; documented
   mismatch (§7.4). Plus GPU training failure story: CUDA errors on 5060 Ti,
   CPU fallback succeeded.

**Liveness / PAD**
6. *“Texture vs CNN — why two?”* — Assignment requires compared strategies;
   texture is explainable/cheap but APCER 1.0 on print (measured useless);
   CNN trades a little BPCER for APCER 0.15–0.30. Evidence chose the CNN.
7. *“Why does texture fail on print?”* — Printed photos reproduce skin-like
   local texture well enough at classroom distances; LBP/FFT cues are too weak
   vs a learned model. Our table proves it — we didn’t guess.
8. *“Define APCER/BPCER/ACER.”* — §10.5. Never swap them: APCER is the
   security error (attack accepted), BPCER the usability error.
9. *“Is your 2.49% ACER meaningless given 99% external APCER?”* — §10.6/10.7
   answer verbatim: in-domain valid + subject-disjoint; cross-domain failure
   diagnosed by LOVO as data coverage; verdict not-deployable.
10. *“Why split by subject/video, not randomly?”* — Frames of one person/video
    are near-duplicates; random splits leak identity and inflate metrics.
    Kaggle’s own SIW splits leaked — we rebuilt them (39/9/9, zero overlap).
11. *“Why freeze early layers / MobileNetV3 at 160×160?”* — Laptop-friendly:
    pretrained features + frozen stem train fast and resist overfitting on
    1,510 spoof frames; MobileNetV3-Small is the spec’s choice; ResNet-18
    ablation done (better LOVO, still not deployable).
12. *“Why class-weighted loss?”* — Real:spoof ≈ 4:1; unweighted would bias to
    “real” — exactly the dangerous direction (raises APCER).
13. *“What attacks remain undefeated?”* — Phone-captured screen replay and
    high-quality print externally (APCER 0.99/0.92), masks untested. Human
    review is the control; more multi-device attack data is the fix.
14. *“Print vs screen — how?”* — Folder-documented labels; video-grouped CV:
    19/20 videos correct, screen recall weakest (0.70). §10.8.

**Data / ethics / fairness**
15. *“Only 5 volunteers — isn’t that too small?”* — Yes vs the 30–50 target;
    compensated with LFW (100 identities, 13,233 images) for recognition
    scale and CASIA-FASD for liveness; limitation stated, not hidden.
16. *“Did people consent?”* — Yes, all 5 (§11); withdrawal = erasure endpoint
    that deletes templates + crops. Gap admitted: consent not enforced in code.
17. *“Fairness results?”* — Appearance checks done qualitatively (cap/
    moustache/beard); demographic fairness not measurable with 5 unlabelled
    identities — future work with FairFace/UTKFace. Don’t claim numbers.
18. *“Where are photos stored?”* — Nowhere long-term except review crops
    (purgable); DB holds encrypted embeddings only. Key in `data/secret.key`,
    gitignored, never committed (verified).

**Engineering / deployment**
19. *“Why SQLite?”* — Deployment simplicity for a classroom system; schema +
    FK integrity verified. Scale limit admitted (single-node).
20. *“Latency / can it handle 40 students?”* — 595 ms/image CPU mean at 1280px;
    detection batches per photo, liveness CNN 0.58 ms/face. Full 40-face
    end-to-end timing is listed as not-yet-measured — say that, don’t invent.
21. *“What if the demo internet/GPU fails?”* — Everything runs on CPU locally;
    GPU was training-only. Fallback: recorded demo + preloaded DB.
22. *“Security of the API?”* — Optional admin key (401 verified), validation
    422s, image bounds, audit log. Default-off key is the known risk (§6).
23. *“What breaks first at scale?”* — Detection recall on back rows/occlusion
    (0.766), PAD cross-domain, single-node SQLite. Roadmap: tiling detection,
    labelled multi-device attack collection, auth on by default.

**Contribution cross-examination (the silent-member trap)**
24. *“Explain your partner’s part.”* — Both members must answer §3’s walkthrough
    and §9/§10 headlines regardless of who built what. Appendix B % = who
    *built* it, never who may *know* it. Rehearse cross-questions tonight.

---

## 15. Numbers cheat sheet (memorize — quote only these)

| Quantity | Value |
|---|---|
| Recognition EER (LFW) | 0.0630 @ thr 0.5308; FAR@0.60 = 0 (0/80); FRR@0.60 = 0.0899; F1 0.950 |
| Latency | 595 ms/image mean CPU (1280px); p95 800 ms |
| Detector recall 4K photos | 640→0.362, 960→0.713, **1280→0.766** |
| Fine-tuned detector (body boxes) | mAP50 **0.9188**, mAP50-95 0.6542 |
| Liveness CNN APCER (print) | 0.30 @0.5 · 0.15 @0.7 (ablation: 0.146/0.091) |
| Liveness texture APCER | **1.000** @0.5 (useless vs print) |
| PAD SIW test | Acc 0.9893 · **ACER 0.0249** · APCER 0.0498 · BPCER 0 · AUC 1.0 |
| PAD external APCER | Screen **0.9913** · Print **0.9165** → not deployable |
| LOVO screen APCER | MobileNet 0.432 · ResNet-18 0.351 (vs 1.0 SIW-only) |
| Medium classifier | Frame acc 0.8935 · video **19/20** · print rec 0.966 · screen rec 0.696 |
| 3-class | Acc 0.9708 · real 1.0 · print 0.979 · screen 0.644 |
| Own data | 5 volunteers · 43 photos · 34 templates · 12 Dec 2026 submission |
| Tests | Backend 6 passed · PAD 5 passed · smoke ALL CHECKS PASSED |

## 16. Pre-submission / pre-demo checklist

- [ ] Fill Appendix B (member / % / viva) — the only blank left in the report draft
- [ ] Enroll Haider + Ahmad into `AI-A` (or deliberately demo the not-in-class flag)
- [ ] Re-enroll Ahmad (4→3) and AbdurRahman (11→10) to fix template drift
- [ ] `POST /api/admin/purge` — remove the 93 resolved review crops
- [ ] **Rotate the Kaggle API key** (was pasted in chat; not in repo)
- [ ] Signed consent forms physically collected from all 5 volunteers
- [ ] Start backend on 8017, verify `/api/health` shows yolo-face + facenet + liveness on
- [ ] Rehearse demo in order: enroll → mark → duplicate-protection → review → CSV → print-spoof attempt (honest expected result) → numbers slide
- [ ] Keep this document + `docs/results.md` + `pad/REPORT.md` open during viva
- [ ] Print/read the cheat sheet (§15) morning-of; run §14 out loud once

**Final rule for the viva:** every claim you make must trace to `docs/results.md`,
`pad/results/*.json`, or a demo you can run. If asked something unmeasured —
latency at 40 faces, demographic fairness, screen APCER in the main app — the
winning answer is: *“We didn’t measure that; here’s why, and here’s how we
would.”* That sentence has saved more vivas than any metric.

---

## 17. Code-verified deep-dive notes (read from source, not docs)

These details were verified against the code on 11 Dec 2026. If a slide or the
older demo script contradicts them, the code wins.

### 17.1 Exact per-face flow in code (`pipeline/engine.py`)

- Singleton `AttendanceEngine.instance()` loads detector/embedder/liveness once;
  gallery (decrypted templates of *active* students) is cached and invalidated
  on enrollment/erasure (`invalidate_gallery()`).
- `_pad_bbox(bbox, shape, ratio)`: expands box by x% of width/height, clamped
  to image. **Embed uses ratio 0.4, liveness uses ratio 0.2** — same face, two
  different crops, because the aligner needs more context than the liveness CNN.
- Spoof-suspect faces **never reach the embedder**: decision is hard-coded
  `MatchDecision("spoof", …)` and the loop continues. (Quote: “a phone replay
  of an enrolled student cannot mark attendance” — engine docstring.)

### 17.2 Embedder specifics (`pipeline/embedder.py`)

- Real: `facenet_pytorch` InceptionResnetV1 (`pretrained="vggface2"`) +
  MTCNN (`image_size=160, margin=32, keep_all=False, post_process=True`).
  `margin=32` is deliberate — tight crops make MTCNN landmark detection fail.
- If MTCNN alignment returns None → fallback plain 160×160 resize,
  `(x−127.5)/128` normalization. Output L2-normalized, **dim 512**.
- Mock mode (auto-fallback only): deterministic hash-seeded 128-d pseudo
  embedding — plumbing test only, **never a recognizer**. Demo safety check:
  `/api/health` must show `detector:"yolo-face"`, `embedder:"facenet-vggface2"`;
  if it shows `mock`, real models failed to load — fix before demo
  (`ATT_PIPELINE_MODE=real` makes it fail loudly instead of silently mocking).

### 17.3 Session merge logic (`routers/attendance.py: mark_session`)

- Across the 2–3 photos, each student keeps their **highest-confidence**
  match (`best` dict) — one person in 3 photos is marked once, at their best score.
- Insert relies on DB constraint `UNIQUE(student_id, course, session_date)`:
  `IntegrityError` → counted as `already_marked` (duplicate protection is a
  *schema* guarantee, not app-level hope).
- Recognized-but-not-in-class faces appear in the preview + `not_enrolled`
  list but are **not** written to the review queue (only spoof/unknown/
  ambiguous are). Review rows store reason, confidence, margin, bbox string,
  and a saved crop JPG (quality 85, UUID name) — cropped face only, never the
  full class photo.
- Annotated previews are base64 data URLs in the response only, downscaled to
  max width 1280 — never written to disk (but responses can be large; §13 risks).
- Statuses actually written: `present` (auto), `confirmed` (review confirm),
  `manual` (teacher override, confidence NULL, ON CONFLICT upsert).

### 17.4 Storage/security specifics (`db.py`, `crypto.py`, `imaging.py`, `main.py`)

- SQLite **WAL** journal mode; `PRAGMA foreign_keys=ON` on every connection;
  FK cascades: deleting a student deletes templates, enrollments, attendance.
  `roll_no` UNIQUE (duplicate → HTTP 409), class `code` UNIQUE.
- Templates: Fernet (AES-128-CBC + HMAC) over float32 bytes; key file
  `data/secret.key` created with mode **0600** or via `ATT_ENCRYPTION_KEY`;
  wrong key/tamper → `InvalidToken` → explicit ValueError. Losing the key =
  losing all templates (rebuild by re-enrollment) — state this if asked backup.
- Uploads: Pillow `MAX_IMAGE_PIXELS = 25_000_000` (decompression-bomb guard)
  + thumbnail to ≤2560×2560 before any processing.
- SPA serving: catch-all resolves the requested path and requires
  `candidate.is_relative_to(frontend/dist)` before serving a file — the
  path-traversal fix; `/api/*` unknown paths return JSON 404, deep links like
  `/students` return `index.html`.
- CORS is dev-only origins (localhost:5173) — production mode is single-origin
  (backend serves the built frontend), so no CORS needed in the demo setup.
- Retention purge (`POST /api/admin/purge`): deletes review rows that are
  resolved **or** older than `RETENTION_DAYS` (default 30) and unlinks crops.

### 17.5 Config knobs examiners may probe (`app/config.py`, all env-overridable)

| Env var | Default | meaning |
|---|---|---|
| `ATT_MATCH_THRESHOLD` | 0.60 | cosine accept threshold |
| `ATT_MATCH_MARGIN` | 0.08 | ambiguity margin |
| `ATT_DET_CONFIDENCE` | 0.50 | YOLO box confidence floor |
| `ATT_DET_IMG_SIZE` | 1280 | detector input size (§7.3) |

| `ATT_LIVENESS` | 1 | liveness on/off |
| `ATT_LIVENESS_CNN_THRESHOLD` | 0.50 | CNN P(real) operating point |
| `ATT_LIVENESS_TEXTURE_THRESHOLD` | 0.35 | texture fallback threshold |
| `ATT_PIPELINE_MODE` | auto | auto / real / mock model loading |
| `ATT_RETENTION_DAYS` | 30 | review-crop retention |
| `ATT_ADMIN_API_KEY` | empty | empty = auth disabled (known risk) |
| `ATT_FACE_MODEL` / `ATT_LIVENESS_CNN` | `models/*.pt` | weight paths |

Why thresholds live in config (docstring, quote it): *“so the report can
justify each operating point with measured FAR/FRR numbers”* — exactly the
Q5 answer in §14.

### 17.6 Frontend map (5 routes, §4 pages)

`/` Mark (UploadPage) · `/classes` · `/students` · `/review` · `/records`.
API client (`frontend/src/api.js`) injects `X-Admin-Key` from localStorage on
every request; CSV download and review-crop images use header-aware blob
fetches (an `<img>`/anchor cannot send the header — that’s why they look
different in code). App shell has the “Admin key” button + online pill fed by
`/api/health`.
