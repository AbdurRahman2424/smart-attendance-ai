# Face PAD (anti-spoofing) classifier

The full final write-up is in [`REPORT.md`](REPORT.md); this file is the quickstart.

Binary presentation-attack detection: `real` (bona fide face) vs `spoof`.
Trained on the GPU box (RTX 5060 Ti, torch 2.11.0+cu128) and evaluated on
subject-disjoint data. All numbers below come from the JSON files in
`results/` - nothing is estimated.

## Datasets (only the ones specified)

| Kaggle dataset | What the public download actually contains |
|---|---|
| `axondata/liveness-detection-real-and-display-attacks-5k` | **sample-only**: 5 real jpgs + 5 screen-replay videos (0.16 GB) |
| `axondata/photo-print-attacks-dataset-1k-individuals` | **sample-only**: 15 print-attack videos (1.15 GB, downloaded with owner approval) |
| `nagatoyuki1218/anti-spoofing-siw-dataset` | 7,586 face frames, real + spoof, 57 subjects (0.29 GB) |

The Axon pages advertise 5,000+ / 7,000+ attacks, but the entire public file
listing is just the `sample/` folders - no full image sets and no subject IDs.
So the trainable dataset is SiW. That also means the requested three classes
(`real` / `print` / `screen`) cannot be built from documented labels: SiW's
spoof filenames carry an undocumented medium field (two values), so they are
used as a single `spoof` class instead of guessing print vs screen.

## Data audit (SiW)

- 7,586 RGB jpgs, 0 unreadable, 0 duplicate hashes
- 6,076 real / 1,510 spoof
- 57 subjects; exactly 12 subjects have any spoof frames
- resolutions 321x321 to 462x462 (already tightly cropped faces - no extra face
  detection is applied for SiW)
- the Kaggle-provided train/val/test splits **leak subjects** (4 shared between
  test and val), so they are ignored

## Subject-wise split (`prepare.py`, seed 42, 70/15/15)

| split | subjects | real | spoof | total |
|---|---|---|---|---|
| train | 39 | 4143 | 1013 | 5156 |
| val | 9 | 974 | 236 | 1210 |
| test | 9 | 959 | 261 | 1220 |

No subject appears in two splits. Spoof-bearing subjects: 8 train / 2 val /
2 test, so every split has both classes.

## Training (`train.py`)

- MobileNetV3-Small, ImageNet-pretrained, `features[:7]` frozen, 1.38 M trainable
  params, 160x160, batch 32, AdamW lr 3e-4, class-weighted cross-entropy,
  cosine schedule, early stopping on validation ACER (patience 6)
- best epoch 8, val ACER 0.0021; ~3 s/epoch on the RTX 5060 Ti
- checkpoint `runs/pad_mobilenetv3/best.pt` on the box; curves in
  `results/base/curves.png`

## Test results (subject-disjoint, `results/base/metrics.json`)

| metric | value |
|---|---|
| accuracy | 0.9893 |
| real P / R / F1 | 0.9866 / 1.0000 / 0.9933 (959) |
| spoof P / R / F1 | 1.0000 / 0.9502 / 0.9745 (261) |
| APCER | 0.0498 |
| BPCER | 0.0000 |
| ACER | 0.0249 |
| ROC AUC | 1.0000 |
| EER | 0.0005 |

Confusion matrix (rows true: real, spoof; cols pred): `[[959, 0], [13, 248]]`.

Caveat: frames from the same subject/video are highly correlated, so these
numbers are optimistic compared with an identity-level measurement, and the
test spoof class comes from only 2 subjects.

Threshold calibration (on the val split) picked 0.5584, which gives test
ACER 0.0287 - slightly worse than 0.5 (0.0249), so the default threshold 0.5
is kept. The ROC is essentially saturated (AUC 1.0), so the choice barely
matters on this dataset.

Per-subject error analysis (`results/base/metrics.json`):

- real frames: mean P(spoof) <= 0.0002 for all 9 test subjects
- spoof frames: mean P(spoof) 0.918 (subject 002, 139 frames) and 0.970
  (subject 018, 122 frames)
- all 14 missed spoof frames (at 0.5) belong to the `f2=3` spoof subtype
  (the replay-like medium); 12 of 14 are subject 002

So the residual errors are concentrated in one spoof medium - the same
replay-like medium that fails completely on the Axon screen videos.

## External screen-replay check (Axon videos, `results/base/external.json`)

The 5 Axon screen-replay videos are cropped with YuNet and scored:

| video | frames | mean P(spoof) | frames flagged (>0.5) |
|---|---|---|---|
| 20240823_194131.mp4 | 44 | 0.0041 | 0% |
| 20240823_194241.mp4 | 46 | 0.0012 | 0% |
| IMG_5915.MOV | 47 | 0.0000 | 0% |
| IMG_5987.MOV | 25 | 0.0000 | 0% |
| VID_20240823_171603.mp4 | 46 | 0.0000 | 0% |

**All 5 screen replays are accepted as real (APCER 100%)**, even though the
5 Axon real photos are correctly scored real (P(spoof) <= 0.0006). The model
learned SiW-specific spoof cues, not generic screen artefacts.

The existing attendance-app liveness CNN (CASIA-FASD + LFW, 80x80) was scored
on the same crops (`results/app_liveness_external.json`): P(real) means are
0.9845, 0.8550, 0.6566, 0.0202, 0.9936, i.e. it fully catches only 1 of the 5
videos as well. Neither model solves phone-captured screen replay.

Print attacks fail the same way (`results/print_external.json`, 1,257 face
crops from the 15 print videos): APCER **0.9165** at 0.5 and 0 of 15 videos
mostly flagged. On the re-extracted screen frames the APCER is 0.9913
(`results/screen_external.json`). The SiW-trained detector does not transfer
to either Axon medium.

## Medium classifier: print vs screen (`train_medium.py`, `results/medium_cv.json`)

The Axon folder names provide documented medium labels, so the print/screen
half of the spec is trained separately from the real/attack detector. 5-fold
CV grouped by video (each fold holds out 3 print + 1 screen video):

- frame accuracy 0.8935 (majority baseline 0.7881)
- print recall 0.9658, screen recall 0.6963
- video-level majority vote **19/20 correct** (0.95)
- confusion (rows true, cols pred): `[[1214, 43], [140, 321]]`

Medium classification is much more learnable than cross-domain PAD; the weak
spot is screen recall - screen frames are often called print. Together the two
models cover the requested classes: binary PAD decides real vs attack, the
medium head names print vs screen.

## Monolithic 3-class model (`train_three_class.py`, `results/three_class_cv.json`)

The same folds with one 3-class head (real = SiW real, print/screen = Axon):

| metric | value |
|---|---|
| accuracy | 0.9708 (mean fold 0.9710) |
| real recall | 1.0000 |
| print recall | 0.9793 |
| screen recall | 0.6443 |

Confusion (rows true, cols pred): `[[4795, 0, 0], [10, 1231, 16], [116, 48, 297]]`.

Caveat: real frames come from SiW while attacks come from Axon, so the high
accuracy is partly a domain shortcut. 116 screen frames were called real, the
same screen-replay weakness seen everywhere else. The two-head setup is
preferred because each head is evaluated on its own honest split instead of
hiding both under one accuracy number.

## Ablation: display-capture augmentations (`results/strong_aug/`)

Adding JPEG recompression, downscale-upscale, blur and grayscale to training:
test ACER 0.0479 (worse than 0.0249), AUC 0.9996, and still 0% of screen frames
flagged. Domain-randomised augmentation did not fix the cross-domain gap.

## Adaptation test: leave-one-video-out (`adapt_screen.py`, `results/screen_lovo.json`)

For each of the 5 screen videos, the model is trained on SiW train + the other
4 videos (spoof) and tested on the held-out video. Video is the split unit
because the Axon release has no subject IDs.

| held-out video | screen APCER | mean P(spoof) | SiW test ACER |
|---|---|---|---|
| 20240823_194131 | 0.1364 | 0.7578 | 0.0552 |
| 20240823_194241 | 0.1087 | 0.8786 | 0.0327 |
| IMG_5915 | 0.7660 | 0.2467 | 0.0479 |
| IMG_5987 | 0.5600 | 0.4320 | 0.0059 |
| VID_20240823_171603 | 0.5870 | 0.4583 | 0.0164 |

Mean screen APCER **0.4316** (vs 1.0 with SiW-only training), mean SiW test
ACER 0.0316, 0 of 5 videos fully flagged. So the architecture can learn
screen-replay cues when they are in the training distribution - the failure is
mostly missing data - but 5 videos do not generalise across capture setups.

Backbone comparison on the same folds (`results/screen_lovo_resnet18.json`):

| backbone | mean screen APCER | mean SiW test ACER | videos fully flagged |
|---|---|---|---|
| MobileNetV3-Small | 0.4316 | 0.0316 | 0/5 |
| ResNet-18 | **0.3510** | **0.0123** | 0/5 |

ResNet-18 adapts better and keeps SiW performance, but per-fold results swing
between ~4% and ~84% APCER for both backbones - with 5 videos this is noise
as much as signal, and neither model is deployable.

## Deployment readiness: NOT ready

- Excellent on the SiW test split, but it does not detect screen or print
  attacks captured on a phone at all - the exact attack an attendance kiosk
  will see (APCER 0.99 screen, 0.92 print).
- The public Axon data is sample-only (5 real images, 5 screen videos, 15 print
  videos, no subject IDs), so it cannot train or properly validate a robust
  print/screen classifier.
- SiW has no documented print-vs-screen labels and only 12 spoof subjects.
- Safe use today: keep it as an extra advisory signal behind the app's existing
  liveness + human review queue, never as the only gate.

To make it deployable: obtain the full Axon data (or record your own print /
phone / monitor attacks with consent), label by medium, split by subject, and
retrain with the same pipeline.

## Reproduce (on the GPU box, from `/home/llm/notebooks/pad`)

```bash
python audit.py                      # dataset audit
python prepare.py                    # subject-wise manifest
python train.py                      # checkpoint + curves
python evaluate.py                   # test metrics
python evaluate_external.py          # screen-replay check (needs yunet.onnx)
python extract_screen_frames.py      # optional: cached face crops
python evaluate_app_liveness.py      # optional: compare app liveness CNN
python adapt_screen.py               # optional: leave-one-video-out adaptation
python train_medium.py               # optional: print vs screen, video-grouped CV
python train_three_class.py          # optional: monolithic real/print/screen CV
python evaluate_frames.py --frames-root data/external/print_frames \
    --manifest data/external/print_frames/manifest.json --out print_frames.json
```

Tests (local machine, from the repo root):

```bash
backend/.venv/bin/python -m pytest pad/test_pad.py -q
```
