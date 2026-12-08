# Face Anti-Spoofing / Presentation-Attack (PAD) Datasets — Availability Report

Date: 2026-12-08 · Project constraints: CPU-only, 6 GB RAM, 72 GB disk, slow network
Verification: 1-byte range GET (`curl -sL -r 0-0 -o /dev/null -w '%{http_code} %{size_download}'`). No dataset was downloaded. `206 1` = reachable and downloadable; `200` = HTML page only.
Note: web search was unavailable (HTTP 402) in this environment, so URLs were probed directly and via the public Hugging Face / Kaggle APIs.

## TL;DR recommendation

| Rank | Dataset | Why |
|---|---|---|
| 1 | **CASIA-FASD** (HF mirror, 69 MB) | Instant, no login, classic print/replay benchmark, tiny enough for CPU |
| 2 | **NUAA** (HF mirror, 394 MB) | Instant, no login, pure texture/print attacks, ideal for a small CNN |
| 3 | **CelebA-Spoof subset** (1.0–1.6 GB Kaggle mirrors) | Attack diversity (print/replay/mask), but NC license and unofficial mirrors |
| 4 | **OULU-NPU test frames** (0.52 GB) | Mobile replay evaluation, small |
| 5 | **Replay-Attack** (Idiap, EULA) | Gold-standard protocols, ~2 GB, but needs a signed agreement |
| 6 | **SiW subset** (0.29 GB) | Diverse replay/print, small |
| 7 | **MSU-MFSD frames** (6.58 GB) | Good eval set, larger download |
| 8 | **3DMAD** (Idiap, EULA) | Only for mask-attack evaluation |
| — | WMCA / HQ-WMCA / Rose-Youtu / CASIA-SURF | Too large, or access dead/login-gated |

For this project, the practical shortlist is **CASIA-FASD + NUAA (no login) + Replay-Attack (if an EULA is acceptable)**, with an OULU-NPU or CelebA-Spoof subset for cross-dataset testing.

## Summary table

| Dataset | Size | Subjects / media | Attacks | Access | Status |
|---|---|---|---|---|---|
| CASIA-FASD (HF mirror) | 69 MB tar.gz | 50 subj / 600 videos (orig.) | print, replay | none | **LIVE** 206 |
| CASIA-FASD (Kaggle full) | 2.17 GB | same | print, replay | Kaggle API | **LIVE** 206 |
| NUAA (HF mirror) | 394 MB tar.gz | 15 subj / 12,614 imgs | print | none | **LIVE** 206 |
| MSU-MFSD (Kaggle frames) | 6.58 GB | 35 subj / 280 videos | print, replay | Kaggle API | **LIVE** 206 |
| OULU-NPU (Kaggle test frames) | 0.52 GB | 55 subj / 4,950 videos (full) | print, replay | Kaggle API | **LIVE** 206 |
| SiW (Kaggle subset) | 0.29 GB | 165 subj / 4,478 videos (full) | print, replay | Kaggle API | **LIVE** 206 |
| Replay-Attack | ~2 GB (est.) | 50 clients / 1,300 videos | print, mobile, HD, video | Idiap EULA | GATED (page live) |
| 3DMAD | ~2–3 GB (est.) | 17 subj / 765 videos / 76,500 fr | 3D mask | Idiap EULA | GATED (page live) |
| WMCA | full 4.7 TB | 72 subj | print, replay, masks, glasses | Idiap EULA (preprocessed RGB free) | GATED, huge |
| HQ-WMCA | full 3.4 TB | 103 subj | print, replay, masks | Idiap EULA (preprocessed free) | GATED, huge |
| CelebA-Spoof (full) | 77–190 GB | 10,177 subj / 625k imgs | print, replay, paper mask, 8 types | mirrors open | **LIVE** (too big) |
| CelebA-Spoof (cropped subset) | 1.59 GB | subset | print, replay, mask | Kaggle API | **LIVE** 206 |
| SiW-M | tens of GB (est.) | 493 subj / 968 videos | 13 types incl. masks, makeup | MSU request form | Official site unreachable |
| Rose-Youtu | n/a | 20 subj / 3,355 videos | print, replay, mask | request form | **DEAD** (form 404) |
| CASIA-SURF | large | ~1,000 subj / 21,000 videos | print, replay, 3D | Google login | GATED |

## Verified open downloads (no login)

All of the following answered `206 1` to a 1-byte range GET, i.e. the files are publicly downloadable.

### Hugging Face (`https://huggingface.co/datasets/<id>/resolve/main/<file>`)

| Repo | File | Size | Content |
|---|---|---|---|
| `akahana/anti-spoofing-casiafasd` | `casiafasd.tar.gz` | 69.3 MB | CASIA-FASD (resized/cropped archive) + parquet index with labels |
| `akahana/anti-spoofing-nuaaaa` | `nuaaaa.tar.gz` | 393.8 MB | NUAA print-attack images |
| `Bahareh0281/CASIA-FASD-Cropped` | `cropped_faces_train_img_color.zip` | 6.8 MB | cropped CASIA-FASD faces + `labels.csv` (too small to be the full set) |

Example URL: `https://huggingface.co/datasets/akahana/anti-spoofing-casiafasd/resolve/main/casiafasd.tar.gz`

### Kaggle (`https://www.kaggle.com/api/v1/datasets/download/<owner>/<slug>`)

The Kaggle download endpoint redirected to a signed URL and returned `206 1` **without any credentials** for all of these. The normal Kaggle CLI/site still expects an account/API token, so treat "no login" as verified for the API endpoint but not guaranteed for every download path.

| Ref | Size | Uploader license | Content |
|---|---|---|---|
| `immada/casia-fasd` | 2.17 GB | MIT (claim) | Full-ish CASIA-FASD |
| `mizaku/oulu-npu-test` | 0.52 GB | Apache 2.0 (claim) | OULU-NPU test frames |
| `nagatoyuki1218/anti-spoofing-siw-dataset` | 0.29 GB | Apache 2.0 (claim) | SiW subset |
| `minhtranv/msu-mfsd-processed-into-frames` | 6.58 GB | MIT (claim) | MSU-MFSD frames |
| `immada/celeba-spoof-cropped` | 1.59 GB | MIT (claim) | CelebA-Spoof cropped |
| `ntthduong/celeba-spoof-001` | 1.07 GB | MIT (claim) | CelebA-Spoof subset |
| `phatntse192617/celeba-spoof-mini` | 0.08 GB | Unknown | CelebA-Spoof mini |
| `hlly34/liveness-detection-zalo-2022` | 2.82 GB | MIT | Liveness video classification set (non-vendor) |
| `tapakah68/anti-spoofing` | 1.45 GB | CC BY-NC-ND 4.0 | Commercial vendor sample (live/replay/print) |

**Licensing caveat:** uploaders relabel third-party datasets. The MIT/Apache/CC0 tags on CASIA-FASD, MSU-MFSD, OULU-NPU, SiW and CelebA-Spoof mirrors are *not* authoritative; the originals are research-only or non-commercial. For a university project this is usually acceptable, but cite the original papers and keep it non-commercial.

## Dataset details

### CASIA-FASD (Chinese Academy of Sciences)
- 50 subjects, 600 videos, 3 resolutions; print and replay (warped photo, cut photo, video) attacks. Research-only agreement originally.
- Official URL `http://www.cbsr.ia.ac.cn/english/FASDB_Agreement.txt` → **404**. Use the mirrors above.
- (a) texture/CNN eval: excellent classic benchmark. (b) CPU training: excellent at 69 MB.

### NUAA Imposter Database
- 15 subjects, 12,614 images (5,105 live + 7,509 print-attack), webcam, pure texture challenge. No formal license (research use).
- Official site is gone; HF mirror verified above. (a) good print-attack eval. (b) excellent for a small CNN.

### MSU-MFSD (Michigan State University)
- 35 subjects, 280 videos, two sessions, print + replay attacks. Research-only.
- Official URL redirects to `https://cse.msu.edu/rgroups/biometrics/Publications/Databases/MSU-MFSD/` → **connection timeout** from here. Kaggle frames mirror works (6.58 GB).
- (a) good eval. (b) workable but needs frame subsampling on 6 GB RAM.

### OULU-NPU (University of Oulu)
- 55 subjects, 4,950 videos, 6 mobile devices, 3 sessions, print + replay. Research agreement required.
- Group page live: `https://www.oulu.fi/en/research-groups/centre-for-machine-vision-and-signal-analysis` (200). No public direct download.
- Kaggle test-frames subset (0.52 GB) is a good small proxy. (a) good mobile-replay eval. (b) good with the subset.

### Replay-Attack (Idiap)
- 50 clients, 1,300 videos; print (fixed/support), mobile, HD, digital-photo and video replay, controlled/adverse lighting. Free for research after EULA.
- Landing page `https://www.idiap.ch/en/dataset/replay-attack` (206/200). DOI `https://doi.org/10.34777/cwcg-7r82` (Zenodo metadata only, **0 files**). Actual files are released through Idiap after accepting the EULA.
- Approx size ~2 GB (estimated; the current page does not state it).
- (a) excellent, with standard protocols. (b) good (~1,300 short low-res videos).

### 3DMAD (Idiap)
- 17 subjects, 765 videos / 76,500 frames, Kinect RGB+depth, 3D mask attacks. Free for research after EULA.
- `https://www.idiap.ch/en/dataset/3dmad` (200). DOI `https://doi.org/10.34777/8w63-0q90` (0 files). Size not published on page (~2–3 GB est.).
- (a) mask-attack eval. (b) moderate; RGB frames are easy to use.

### WMCA / HQ-WMCA (Idiap)
- WMCA: 72 subjects; HQ-WMCA: 103 subjects. Print, replay, rigid/silicone/paper masks, glasses. Multi-channel RGB/depth/IR/thermal.
- `https://www.idiap.ch/en/dataset/wide-multi-channel-presentation-attack-wmca` (200), `https://www.idiap.ch/en/dataset/hq-wmca` (200). Preprocessed RGB version free after EULA; full versions are **4.7 TB / 3.4 TB** on hard drive.
- (a) excellent for mask/multimodal eval. (b) **not suitable** here (size, RAM).

### CelebA-Spoof
- 625,537 images, 10,177 subjects, 8 attack types (print, replay, paper mask, etc.). Original license: non-commercial (CC BY-NC-ND 4.0).
- Official repo `https://github.com/ZhelongLiu/CelebA-Spoof` → **404** (removed). Full mirrors: HF `Ar4ikov/celebA_spoof` 187 GB, `namkuner/CelebA-Spoof-Dataset` 79.9 GB, Kaggle `attentionlayer241/celeba-spoof-for-face-antispoofing` 77.25 GB. Small subsets: Kaggle `immada/celeba-spoof-cropped` 1.59 GB, `ntthduong/celeba-spoof-001` 1.07 GB, `phatntse192617/celeba-spoof-mini` 0.08 GB; HF `UniqueData/celeba-spoof-dataset` 0.35 GB (vendor preview).
- (a) excellent diversity for eval. (b) good only with a small subset.

### SiW / SiW-M (Michigan State University)
- SiW: 165 subjects, 4,478 videos, print + replay. SiW-M: 493 subjects, 968 videos, 13 attack types including masks and makeup. Research request required.
- Official CVLab site `http://cvlab.cse.msu.edu/project-si-trust.html` → **timeout**. Kaggle SiW subset verified (0.29 GB).
- (a) SiW-M is the best mask-type eval. (b) only the small SiW subset is practical.

### Rose-Youtu (ROSE Lab NTU + Youtu)
- 20 subjects, 3,355 videos, RGB/depth/IR, print/replay/mask. Request-based.
- `http://rose1.ntu.edu.sg/Datasets/requestUserInfo.asp?productID=19` returns HTTP 200 but the page body is **"404 Page Not Found"** → access effectively dead. Not usable.

### CASIA-SURF (Chinese Academy of Sciences)
- Multi-modal RGB/depth/IR PAD challenge data (thousands of subjects/videos), print/replay/3D attacks. `https://sites.google.com/qq.com/face-anti-spoofing/welcome/challengecvpr2019` redirects to **Google sign-in** → login required; large. Not recommended here.

## Other options worth knowing
- **LCC-FASD (Idiap)**: landing page now 404; Kaggle mirrors exist (`faber24/lcc-fasd`, `aleksandrpikul222/lcc-fasd`, 5.2 GB each). Only if you need a larger crowd-collected replay set.
- **SMAD / UVAD (Idiap)**: dataset pages return 404 now; treat as retired.
- **Vendor "PAD" sets** (UniDataPro, UniqueData, AxonData, tapakah68, trainingdatapro): these are commercial previews of paid datasets, not independent public corpora. Their HF/Kaggle sizes are tiny samples. Skip for a university project.

## Practical plan for this project
1. Pull `akahana/anti-spoofing-casiafasd` (69 MB) and `akahana/anti-spoofing-nuaaaa` (394 MB) from HF. No login, fits RAM/disk easily.
2. Train a small CNN (e.g. MobileNetV3-Small or a 4-block custom CNN at 96–128 px) on frames with live/spoof labels; evaluate cross-dataset (CASIA → NUAA).
3. If an EULA is acceptable, request Replay-Attack from Idiap for a proper video-based evaluation with standard protocols.
4. Optionally add the OULU-NPU test frames (0.52 GB) or a CelebA-Spoof cropped subset (1–1.6 GB) for replay/mask diversity.
5. Avoid WMCA/HQ-WMCA, full CelebA-Spoof, SiW-M and CASIA-SURF: too large or inaccessible for this hardware.
