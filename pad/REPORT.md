# Face Presentation Attack Detection - Final Report

Project: anti-spoofing extension for the Smart Attendance system.
Environment: GPU box, RTX 5060 Ti 16 GB, torch 2.11.0+cu128.
All numbers below are measured; the raw JSON/plots are in `results/`.

## 1. Summary

A binary PAD (presentation attack detection) model and a print/screen medium
classifier were trained on the datasets that were available. On the SiW test
split the PAD model reaches **ACER 2.49%** (APCER 4.98%, BPCER 0%) with
**AUC 1.0**. On phone-captured Axon attacks it accepts **99.1% of screen** and
**91.7% of print** frames as real. The medium classifier is much more robust:
**19/20 held-out videos** correct.

Verdict: **research prototype, not deployable** as an authentication gate. It
is useful as an advisory signal and as evidence of a correct PAD pipeline.

## 2. Data

Only the datasets selected for the project were used:

| Dataset | Public content | Used |
|---|---|---|
| `axondata/liveness-detection-real-and-display-attacks-5k` | sample only: 5 real jpgs + 5 screen videos | screen attacks |
| `axondata/photo-print-attacks-dataset-1k-individuals` | sample only: 15 print videos (1.15 GB) | print attacks |
| `nagatoyuki1218/anti-spoofing-siw-dataset` | 7,586 frames, real + spoof, 57 subjects | PAD training |

The Axon releases contain only `sample/` folders despite advertising 5,000+ /
7,000+ attacks, and have no subject IDs. SiW's spoof filenames carry an
undocumented medium field, so SiW spoof frames are treated as one class.

## 3. Data audit (SiW)

- 7,586 RGB jpgs, 0 unreadable, 0 duplicate hashes
- 6,076 real / 1,510 spoof; 57 subjects, only 12 with spoof frames
- 321x321 to 462x462, already tightly cropped faces
- the Kaggle train/val/test splits share subjects (leakage) and were discarded

## 4. Split

Subject-wise, 70/15/15, seed 42, zero overlap:

| split | subjects | real | spoof | total |
|---|---|---|---|---|
| train | 39 | 4143 | 1013 | 5156 |
| val | 9 | 974 | 236 | 1210 |
| test | 9 | 959 | 261 | 1220 |

## 5. Models

| Model | Backbone | Training |
|---|---|---|
| PAD real vs spoof | MobileNetV3-Small, `features[:7]` frozen | 160x160, batch 32, AdamW 3e-4, weighted CE, early stop on val ACER |
| PAD backbone ablation | ResNet-18, stem+layer1/2 frozen | same recipe |
| Medium print vs screen | MobileNetV3-Small | video-grouped 5-fold CV |
| 3-class real/print/screen | MobileNetV3-Small | same folds as medium |

## 6. Results

### 6.1 PAD on SiW test (subject-disjoint)

| Metric | Value |
|---|---|
| accuracy | 0.9893 |
| real P/R/F1 | 0.9866 / 1.0000 / 0.9933 |
| spoof P/R/F1 | 1.0000 / 0.9502 / 0.9745 |
| APCER | 0.0498 |
| BPCER | 0.0000 |
| ACER | 0.0249 |
| ROC AUC / EER | 1.0000 / 0.0005 |

Confusion matrix: `[[959, 0], [13, 248]]`.
All 14 missed spoof frames are the `f2=3` spoof subtype; 12 of them belong to
one subject. Real-frame mean scores are <= 0.0002 for every test subject.
Threshold calibrated on validation (0.5584) gives test ACER 0.0287, slightly
worse than 0.5, so 0.5 is kept.

### 6.2 PAD on Axon external data

| Medium | Frames | APCER @0.5 | Videos mostly flagged |
|---|---|---|---|
| Screen | 461 | 0.9913 | 0/5 |
| Print | 1,257 | 0.9165 | 0/15 |

The attendance app's existing liveness CNN (CASIA-FASD + LFW) also accepts
most screen videos as real (only 1 of 5 fully flagged). Neither model solves
phone-captured replay.

### 6.3 Adaptation (leave-one-video-out)

Training with 4 of the 5 screen videos and testing on the fifth:

| Backbone | Mean screen APCER | Mean SiW test ACER |
|---|---|---|
| MobileNetV3-Small | 0.4316 | 0.0316 |
| ResNet-18 | 0.3510 | 0.0123 |

Per-fold results swing from ~4% to ~84%, so with 5 videos this is noisy. The
large drop from 100% shows the main gap is data coverage, not architecture.

### 6.4 Medium classifier (print vs screen, video-grouped CV)

- frame accuracy 0.8935 (majority baseline 0.7881)
- print recall 0.9658, screen recall 0.6963
- video-level majority vote 19/20 (0.95)
- confusion `[[1214, 43], [140, 321]]`

### 6.5 Monolithic 3-class model

| Metric | Value |
|---|---|
| accuracy | 0.9708 |
| real recall | 1.0000 |
| print recall | 0.9793 |
| screen recall | 0.6443 |

Confusion `[[4795, 0, 0], [10, 1231, 16], [116, 48, 297]]`. Real frames come
from SiW and attacks from Axon, so part of this accuracy is a domain shortcut.
Screen frames are the recurring failure mode (116 called real).

### 6.6 Ablation: display-capture augmentation

Adding JPEG recompression, downscale-upscale, blur and grayscale: SiW test
ACER 0.0479 (worse than 0.0249) and still 0% of screen frames flagged. It did
not close the domain gap.

## 7. Deployment decision

Not ready as the only authentication gate. Recommended use today:
PAD score as an advisory signal behind the existing liveness check and the
human review queue, with the medium head only used to tag an already-flagged
attack as print or screen.

Reasons:
1. cross-domain APCER is ~0.92-0.99 on the only external attack data;
2. public Axon data is sample-only and unlabelled by subject;
3. SiW has 12 spoof subjects and no documented medium labels;
4. frame-level SiW metrics are optimistic because frames from one person are
   highly correlated.

## 8. Limitations

- Small, imbalanced spoof set (1,510 SiW frames; 208-1,718 Axon frames).
- The face crops for external tests come from YuNet; detection failures could
  bias those numbers (all sampled frames produced faces at threshold 0.4).
- No demographic breakdown is possible: the datasets do not publish labels.
- The 3-class accuracy is inflated by source-domain separation.

## 9. What is needed from the project owner

1. **Rotate the Kaggle API key** - it was pasted in chat (not stored in the repo).
2. **Decide the submission scope** - whether the PAD extension goes into the
   course report; if yes, fill the remaining `[FILL]` items in
   `docs/report-draft.md` (group names, date, screenshots, fairness, references,
   contributions).
3. **More attack data for deployment** - record print / phone / monitor attacks
   with consent across devices and lighting, or obtain the full Axon datasets
   from the vendor. This is the single thing that would move the external
   numbers.
4. **Attendance app data** - consent signatures and more enrollment photos;
   the class roster is missing Haider and Ahmad and two students have template
   drift (Ahmad 4 files/3 templates, Abdur Rahman 11/10).
5. **Integration decision** - whether the PAD score should be wired into the
   app UI/API as a second liveness signal (it is currently a standalone
   pipeline by design).
6. **Checkpoint handling** - model weights are gitignored; the trained
   checkpoint lives on the GPU box at
   `/home/llm/notebooks/pad/runs/pad_mobilenetv3/best.pt`. Tell me if you want a
   copy on the laptop.

## 10. Reproduction

On the GPU box in `/home/llm/notebooks/pad`:

```bash
python audit.py                 # data audit
python prepare.py               # subject-wise manifest
python train.py                 # binary PAD (+ --strong-aug ablation)
python evaluate.py --calibrate  # metrics, calibration, per-subject
python evaluate_external.py     # Axon video check
python train_medium.py          # print vs screen CV
python train_three_class.py     # 3-class CV
python adapt_screen.py          # LOVO adaptation (+ --backbone resnet18)
```

Tests on the workstation:

```bash
backend/.venv/bin/python -m pytest pad/test_pad.py -q   # 5 passed
```

## 11. Artifacts

| File | Content |
|---|---|
| `audit.py` | dataset audit |
| `prepare.py` | cleaning + subject split |
| `train.py`, `evaluate.py` | binary PAD |
| `evaluate_external.py`, `evaluate_frames.py` | external checks |
| `extract_screen_frames.py` | face-crop frames from Axon videos |
| `adapt_screen.py` | LOVO adaptation |
| `train_medium.py`, `train_three_class.py` | medium / 3-class models |
| `evaluate_app_liveness.py` | comparison with the app CNN |
| `results/` | measured JSON metrics and plots |
| `README.md` | quickstart and all result tables |
