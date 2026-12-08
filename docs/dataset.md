# Dataset Requirements

This document defines what data the smart-attendance project needs, why, and
how it must be collected. It matches the A4 assignment minimums and the folder
layout expected by `scripts/evaluate.py` and `scripts/train_liveness.py`.

## 1. What the dataset is used for

| Consumer | Purpose |
|---|---|
| Enrollment gallery | Templates the system matches against |
| Evaluation probes | Genuine, impostor and spoof measurements (FAR/FRR/EER, APCER/BPCER) |
| Liveness training | Real-vs-spoof CNN (`train_liveness.py`) |

## 2. Minimum sizes

| Component | Assignment minimum | Recommended | Location |
|---|---|---|---|
| Enrolled identities | 30–50 | 30 (course size permitting) | `data/eval/gallery/<name>/` |
| Enrollment images per identity | ≥ 10 | 15–20 | same folder |
| Test sessions (realistic conditions) | ≥ 3 | 4 (classroom, corridor, low light, occlusion) | `data/eval/genuine/<name>/` |
| Unknown / impostor persons | ≥ 10 | 10–15 | `data/eval/impostors/<name>/` |
| Spoof samples | ≥ 100 | 150+ (≥ 50 per attack type) | `data/eval/spoof/<attack>/` |
| Liveness training images | enough to train | ≥ 200 real, ≥ 300 spoof | `data/liveness/{real,spoof}/` |

Impostors are people who are **never enrolled** in any other part of the dataset.

## 3. Folder layout

```
data/
├── eval/
│   ├── gallery/<student>/*.jpg          # enrollment (10+ per student)
│   ├── genuine/<student>/*.jpg          # test probes of enrolled students
│   ├── impostors/<person>/*.jpg         # unknown people
│   └── spoof/
│       ├── print/*.jpg                  # printed photo held to camera
│       ├── screen/*.jpg                 # phone screen, still image
│       └── replay/*.jpg                 # video replay on a phone
└── liveness/
    ├── real/*.jpg                       # bona fide face crops
    └── spoof/*.jpg                      # attack face crops
```

File names may be anything; the folder name is the identity or attack type.

## 4. Collection protocol

### Enrollment (per consenting student)
1. One sitting, 10+ images: frontal, ~±30° yaw, up/down tilt.
2. Varied lighting: daylight, ceiling light, shadowed side.
3. Varied expression (neutral, smile) and glasses on/off.
4. Keep at least one image with the accessory (cap/glasses) the person normally wears.

### Test sessions (per session, whole class)
1. At least 3 sessions on different days or conditions.
2. Include classroom distance, corridor light, and one degraded session
   (low light or mask/glasses/cap occlusion).
3. Class-photo style: several people per frame is preferred; it tests
   multi-face detection and the margin logic.
4. Note the condition of each session (date, room, lighting, device).

### Impostors
1. 10+ people not enrolled anywhere.
2. Several images each, same conditions as genuine probes.

### Spoof samples (only on your own enrolled test accounts)
1. **Print**: face printed on paper (A4), held at different distances/angles.
2. **Screen**: still face on a phone/laptop screen.
3. **Replay**: recorded video played back on a screen.
4. 30+ images per attack type, varied distance, angle, lighting, screen brightness.
5. Never attack real institutional systems; only your own accounts.

## 5. Consent and ethics (mandatory)

- Written, informed consent before any photo is taken.
- Participants must be told: what is collected, why, who can access it,
  retention period, and the right to withdraw and have data deleted.
- Students only (adults); no minors.
- No images from social media or from people who did not consent.
- Data is deleted at the end of the course unless participants agree otherwise.
- Store data on an encrypted disk, access-controlled; share only anonymized
  samples in the submission.
- Attendance decisions must keep a manual fallback and an appeals path.

## 6. Quality criteria

Keep the data deliberately imperfect, as real classrooms are:

- blur and motion artifacts
- side angles and uneven lighting
- partial occlusion (glasses, mask, cap)
- similar-looking people
- appearance change across sessions (haircut, beard, glasses)

Exclude or log separately:
- corrupt/unreadable files
- exact duplicates
- mislabeled images (wrong identity in a folder)
- images where no face is detectable (record the count; they matter for failure analysis)

## 7. Splits and leakage rules

1. Gallery identities and impostor identities never overlap.
2. For liveness training, split by **capture session**, not by random frame:
   the same spoof object must not appear in both train and validation.
3. Choose the recognition threshold on a tuning split; report final numbers
   on unseen probes. Never tune and report on the same images.

## 8. Dataset description deliverable (for the report)

Include a table with per-component counts, devices used, conditions per
session, consent process, anonymization approach, and limitations
(e.g. small sample per subgroup → be honest about fairness conclusions).

## 9. Checklist before running the evaluation

- [ ] Consent forms signed and stored separately from images
- [ ] ≥ 30 enrolled identities with ≥ 10 images each
- [ ] ≥ 3 test sessions with documented conditions
- [ ] ≥ 10 impostors
- [ ] ≥ 100 spoof samples across ≥ 2 attack types
- [ ] Folders match the layout in section 3
- [ ] Duplicates and mislabels removed
- [ ] Liveness train/val split by session
- [ ] Retention date recorded; deletion plan agreed with participants
