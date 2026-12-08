# Multi-face / crowd / classroom face datasets

Research for a CPU-only (6 GB RAM, 72 GB disk, slow network) university attendance project.
Checked 2026-12-08 from this machine with range requests:
`curl -sL -o /dev/null -w '%{http_code} %{size_download}' --max-time 25 -r 0-0 <url>`
(HTTP 206 = server honours range requests and file exists; no dataset was downloaded).
Official Google Drive links were checked through their public "virus scan" confirmation page, which reports file name and size.

## Ranked recommendation

| # | Dataset | Size | Images / faces | Multi-face? | Classroom? | Identities? | Verdict |
|---|---------|------|----------------|-------------|------------|-------------|---------|
| 1 | SCUT-HEAD (Part A) | 171 MB | 2,000 imgs / 67,321 heads | Yes, dense | **Yes, real classroom CCTV** | No (heads) | Best domain match for detection |
| 2 | WIDER FACE (val + annotations) | 363 MB + 3.6 MB | 3,226 val imgs (32,203 total / 393,703 faces) | Yes, crowds & groups | Some school/student scenes | No | Standard multi-face detection benchmark |
| 3 | FDDB | 579 MB | 2,845 imgs / 5,171 faces | Yes, many group photos | No | No | Classic detection benchmark, easy download |
| 4 | LFW Multi-Faces subset | 130 MB | LFW images, multi-face subset | Yes | No | **Yes** (LFW identities) | Small identity-aware multi-face test |
| 5 | BasitAliii/student_face_dataset | 144 MB | ~18 students x 10-20 imgs | No (face crops) | **Yes, classroom identities** | **Yes** (18) | Recognition-side test only |
| 6 | AFW | 49 MB | ~205 imgs / ~468 faces | Yes, group photos | No | No | Tiny group-photo sanity set |
| 7 | CrowdHuman (val subset) | 2.49 GB + 23 MB | 4,370 val imgs (~24k total) | Yes, dense people | No | No | Only if head/person detection is needed |
| 8 | MALF | - | ~5,254 imgs / ~11,931 faces | Yes | No | No | Official download dead; no mirror found |
| 9 | AFLW | - | 25,993 faces | Yes (many multi-face imgs) | No | Partial | Host unreachable; licence agreement needed |

Recommended starter bundle: SCUT-HEAD Part A + WIDER val + FDDB + LFW Multi-Faces + BasitAliii = ~1.4 GB, comfortably within disk/RAM limits.

---

## 1. SCUT-HEAD (best classroom match) - RECOMMENDED
- **Content:** 4,405 images, 111,251 head boxes. Part A: 2,000 images / 67,321 heads sampled from university classroom surveillance video. Part B: 2,405 web images / 43,930 heads. PASCAL-VOC-style annotations, train/test splits.
- **Size:** Part A 171 MB, Part B 279 MB (450 MB total).
- **License:** No explicit licence file in the GitHub release. Academic/research use; cite Peng et al., arXiv:1803.09256. Not for redistribution/commercial use.
- **URLs (verified):**
  - GitHub: https://github.com/HCIILAB/SCUT-HEAD-Dataset-Release
  - Part A: https://drive.google.com/open?id=1yaOF9os5wPVNNG4GVzNyULLVe74vdrBE (public; confirm page says `SCUT_HEAD_Part_A.zip (171M)`)
  - Part B: https://drive.google.com/open?id=1LZ_KlTPStDEcqycfqUkDkqQ-aNMMC3cl (public; `SCUT_HEAD_Part_B.zip (279M)`)
- **Access:** No login. Google Drive shows a virus-scan confirmation for >100 MB; `gdown` or the confirm token handles it.
- **Suitability:** Excellent for multi-face/head detection in lecture halls; heavily occluded, varied poses, small heads. No identities, so detection/attendance counting only, not recognition.

## 2. WIDER FACE - RECOMMENDED
- **Content:** 32,203 images, 393,703 faces, 61 event classes. Splits: 12,880 train / 3,226 val / 16,097 test. Test annotations are not public (server evaluation).
- **Size:** Full 3.68 GB; val 363 MB (recommended); train 1.47 GB; test 1.84 GB; annotations 3.6 MB.
- **License:** CC BY-NC-ND 4.0 on the Hugging Face card; non-commercial research use. Do not redistribute modified copies.
- **URLs (verified, HTTP 206):**
  - Val: https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_val.zip
  - Train: https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_train.zip
  - Test: https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_test.zip
  - Annotations: https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/wider_face_split.zip
  - Official site: http://shuoyang1213.me/WIDERFACE/ (works)
  - Official Google Drive mirrors (public; confirm page sizes: train 1.4 G, val 346 M, test 1.7 G):
    - https://drive.google.com/file/d/15hGDLhsx8bLgLcIRD5DhYt5iBxnjNF1M/view
    - https://drive.google.com/file/d/1GUCogbp16PMGa39thoMMeWxp7Rp5oM8Q/view
    - https://drive.google.com/file/d/1HIfDbVEWKmsYKJZm4lchTBDLW5N7dY5T/view
- **Access:** No login. Hugging Face is the most reliable mirror.
- **Suitability:** The de-facto multi-face detection benchmark: group photos, parades, meetings, school/student scenes. Great for measuring detector recall on small/occluded faces. No identities.

## 3. FDDB - RECOMMENDED
- **Content:** 2,845 images, 5,171 annotated faces (ellipses), 10 folds; images from Yahoo News, many group photos.
- **Size:** 579 MB images + small annotation archive.
- **License:** "This dataset is for academic research purposes only" (official page). Images are from Faces in the Wild, so original copyrights apply.
- **URLs (verified, HTTP 206):**
  - Images: https://huggingface.co/datasets/tahirishaq10/fddb_dataset/resolve/main/originalPics.tar.gz
  - Annotations: https://huggingface.co/datasets/tahirishaq10/fddb_dataset/resolve/main/FDDB-folds.tgz
  - Official site: http://vis-www.cs.umass.edu/fddb/ (did not resolve from this network; mirror works)
- **Access:** No login via Hugging Face.
- **Suitability:** Good general multi-face test set with difficult poses/occlusion; no identities. Easy to run on CPU at modest resolution.

## 4. LFW Multi-Faces subset - RECOMMENDED for identification
- **Content:** LFW samples with multiple faces per identity/image, split into "ingestion" and "recovery" sets to test a face-recognition system.
- **Size:** 69 MB + 61 MB (130 MB total).
- **License:** Original LFW is academic research only. The Hugging Face uploader tagged it Apache-2.0, but that does not override the underlying LFW/photo rights; treat as research-only.
- **URLs (verified, HTTP 206):**
  - https://huggingface.co/datasets/vilsonrodrigues/lfw/resolve/main/lfw_multifaces-ingestion.zip
  - https://huggingface.co/datasets/vilsonrodrigues/lfw/resolve/main/lfw_multifaces-retrieval.zip
  - Dataset page: https://huggingface.co/datasets/vilsonrodrigues/lfw
- **Access:** No login.
- **Suitability:** Small, identity-aware, exactly the "detect several faces then identify each" workflow. Exact image count is undocumented; inspect after download.

## 5. Classroom identities: BasitAliii/student_face_dataset - OPTIONAL
- **Content:** 18 students from a classroom, 10-20 images each (~180-360 face images), metadata.json with age/gender.
- **Size:** 144 MB.
- **License:** CC-BY-4.0 per card; the card itself warns to obtain participant consent.
- **URL (verified, HTTP 206):** https://huggingface.co/datasets/BasitAliii/student_face_dataset/resolve/main/student_face_dataset.zip
- **Access:** No login.
- **Suitability:** Single-face classification crops, not multi-face scenes. Useful for testing the recognition/embedding half and building a tiny classroom gallery to paste into crowd images.

## 6. AFW (Annotated Faces in the Wild) - OPTIONAL
- **Content:** ~205 images / ~468 faces with bounding boxes, pose and landmarks; many group photos. (Counts are commonly cited; not re-verified here.)
- **Size:** 48,845,022 bytes (49 MB).
- **License:** Research use; no explicit licence on the original UCI page.
- **URL (verified via Wayback, HTTP 206, original content length 48,845,022):**
  - http://web.archive.org/web/20150703022802id_/http://www.ics.uci.edu/~xzhu/face/AFW.zip
  - Original page (now broken): http://www.ics.uci.edu/~xzhu/face/
  - Optional code/annotations: http://web.archive.org/web/20150703022709id_/http://www.ics.uci.edu/~xzhu/face/face-release1.0-basic.zip (8.7 MB)
- **Access:** No login, but Wayback is slow; download once and cache.
- **Suitability:** Tiny but genuinely multi-face; good smoke test, too small for evaluation.

## 7. CrowdHuman - ONLY IF HEAD DETECTION IS NEEDED
- **Content:** ~24,370 images (15k train / 4.37k val / 5k test), ~470k person instances with full, visible and head boxes.
- **Size:** Full mirror 14.22 GB (too big for this project); val subset 2.49 GB + 23 MB annotations.
- **License:** Non-commercial research and educational use only; no redistribution (Megvii terms on the official page).
- **URLs (verified, HTTP 206):**
  - Val images: https://huggingface.co/datasets/sshao0516/CrowdHuman/resolve/main/CrowdHuman_val.zip
  - Val annotations: https://huggingface.co/datasets/sshao0516/CrowdHuman/resolve/main/annotation_val.odgt
  - Train annotations: https://huggingface.co/datasets/sshao0516/CrowdHuman/resolve/main/annotation_train.odgt
  - Official: https://www.crowdhuman.org/download.html (works)
- **Access:** No login on Hugging Face. The official Google Drive file IDs on the site returned HTTP 404 when checked, so use the mirror.
- **Suitability:** Dense crowds and heads, but faces are often tiny/back-facing. Heavy for a 6 GB CPU box; preprocess/resize.

## 8. MALF (Multi-Attribute Labelled Faces) - NOT AVAILABLE
- **Content (commonly cited):** ~5,254 images / ~11,931 faces, multi-attribute (pose, occlusion, gender, age), designed for multi-face scenes.
- **License:** Research-only (CBSR terms).
- **URL checked:** http://www.cbsr.ia.ac.cn/english/MALF/MALF.zip -> **HTTP 404**.
- **Other checks:** MALF page is gone from the CBSR site; no Hugging Face copy; Wayback CDX has no archived MALF URLs; Kaggle search did not surface a MALF dataset.
- **Access:** None verified without login. Do not plan around it.

## 9. AFLW (Annotated Facial Landmarks in the Wild) - NOT AVAILABLE HERE
- **Content:** 25,993 annotated faces (verified in archived table), ~21,997 images, many images contain several faces.
- **License:** Research-only licence agreement; registration/agreement required.
- **URL checked:** https://lrs.icg.tugraz.at/research/aflw/ -> **connection timeout (000)** from this network.
- **Access:** Archived page exists (http://web.archive.org/web/20170513171430/http://lrs.icg.tugraz.at/research/aflw/) but the data requires accepting the licence; no no-login direct file was verified.

---

## Other datasets considered and why they were dropped
- **CrowdHuman / HollywoodHeads / Brainwash:** head/person detection at scale; too large or too far from classroom face recognition. HollywoodHeads and Brainwash are multi-GB.
- **Roboflow Universe classroom/attendance projects:** site returned HTTP 403 to unauthenticated requests; downloads require a free account/API key. Not usable under "no login".
- **Kaggle classroom/attendance datasets:** Kaggle metadata API is public, but dataset downloads require an account/API token. Several "classroom face" datasets exist there; none could be verified as a direct no-login download.
- **PIPA (People in Photo Albums):** ideal group-photo identities, but the MIT page returns HTTP 403 and access is restricted.
- **PASCAL Faces:** original VGG page is gone (HTTP 404) and no Wayback snapshot exists.
- **LFW full (13,233 images / 5,749 identities):** available on Hugging Face (e.g. https://huggingface.co/datasets/vilsonrodrigues/lfw), but mostly one centred face per image; use the Multi-Faces subset above instead.

## Practical notes for the project
- WIDER val and FDDB are enough to measure multi-face detection recall/precision on CPU.
- SCUT-HEAD Part A is the only freely available, genuinely classroom-like crowd set; use it as the domain test.
- For identification, combine LFW Multi-Faces (multi-face, identities) with the 18-person classroom set (domain identities), or paste the classroom crops into SCUT/WIDER backgrounds to synthesise attendance scenes.
- Prefer the Hugging Face mirrors: they honour HTTP range requests, need no login, and were reachable from this network while several university hosts were not.
