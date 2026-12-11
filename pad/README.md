# Face PAD (anti-spoofing) classifier

Binary presentation-attack detection: `real` (bona fide face) vs `spoof`.
Trained on the GPU box (RTX 5060 Ti, torch 2.11.0+cu128) and evaluated on
subject-disjoint data. All numbers below come from the JSON files in
`results/` - nothing is estimated.

## Datasets (only the ones specified)

| Kaggle dataset | What the public download actually contains |
|---|---|
| `axondata/liveness-detection-real-and-display-attacks-5k` | **sample-only**: 5 real jpgs + 5 screen-replay videos (0.16 GB) |
| `axondata/photo-print-attacks-dataset-1k-individuals` | **sample-only**: 15 print-attack videos (1.15 GB - not downloaded) |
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

## Ablation: display-capture augmentations (`results/strong_aug/`)

Adding JPEG recompression, downscale-upscale, blur and grayscale to training:
test ACER 0.0479 (worse than 0.0249), AUC 0.9996, and still 0% of screen frames
flagged. Domain-randomised augmentation did not fix the cross-domain gap.

## Deployment readiness: NOT ready

- Excellent on the SiW test split, but it does not detect a screen replay from
  a phone camera at all - the exact attack an attendance kiosk will see.
- The public Axon data is sample-only (5 real images, 5 screen videos, 15 print
  videos, no subject IDs), so it cannot train or properly validate a robust
  print/screen classifier.
- SiW has no documented print-vs-screen labels and only 12 spoof subjects.
- Safe use today: keep it as an extra advisory signal behind the app's existing
  liveness + human review queue, never as the only gate.

To make it deployable: obtain the full Axon data (or record your own print /
phone / monitor attacks with consent), label by medium, split by subject, and
retrain with the same pipeline. If a >1 GB print sample download is wanted,
`pad/` can pull it with your approval.

## Reproduce (on the GPU box, from `/home/llm/notebooks/pad`)

```bash
python audit.py                      # dataset audit
python prepare.py                    # subject-wise manifest
python train.py                      # checkpoint + curves
python evaluate.py                   # test metrics
python evaluate_external.py          # screen-replay check (needs yunet.onnx)
python extract_screen_frames.py      # optional: cached face crops
python evaluate_app_liveness.py      # optional: compare app liveness CNN
```
