# Face Recognition / Verification Dataset Survey

Surveyed **2026-12-08** from this machine (CPU-only target, 6 GB RAM, 72 GB free disk, slow network).
No dataset archive was downloaded. Availability was checked with one-byte range GETs:

```bash
curl -sL -o /dev/null -w '%{http_code} %{size_download}' --max-time 25 -r 0-0 <url>
```

**LFW host is unreachable here:** `vis-www.cs.umass.edu` has no DNS answer (`curl: (6) Could not resolve host`). Use the Hugging Face mirror below instead.

## At a glance

| Dataset | Size | Identities / images | Access | Verdict |
|---|---|---|---|---|
| **LFW** | 190 MB | 5,749 / 13,233 | Open (HF mirror) | **#1** |
| **CPLFW** | 170 MB | 3,929 / 11,648 | Open (HF mirror) | **#2** |
| **CFP-FP** | 86 MB | 500 / 7,000 | Open (direct) | **#3** |
| **CALFW** | 297 MB | 4,025 / 12,174 | Open (HF mirror) | **#4** |
| **AgeDB-30** | ~180 MB (HF) / 1.39 GB (official) | ~568 / 16,488 | Open HF; official zip is password-protected | **#5** |
| UTKFace | 107 MB cropped / 1.05 GB full | no identity labels / ~24 K | Open (HF) | Auxiliary only |
| DigiFace-1M | 24.9 GB total; 2.9–3.4 GB per part | 110 K / 1.22 M | Open (direct) | Training subset |
| CASIA-WebFace | 4.10 GiB official; 9.5 GB mirror | 10,575 / 494,414 | Signed agreement; HF mirror open | Training subset |
| CelebA | 1.41 GB | 10,177 / 202,599 | HF mirror open; original agreement | Auxiliary |
| VGGFace2 | 40 GB gated / 354 GB open mirror | 9,131 / 3.31 M | Gated or open mirror | Too big |
| MS1M (V2) | 58 GB | ~85 K / ~5.8 M | Agreement / open mirror | Too big |
| FairFace | 2.67 GB | none / 108,501 | Open (CC-BY-4.0) | Bias eval only |

---

## 1. LFW (Labeled Faces in the Wild)

- **Size:** 190.4 MB, 13,233 JPGs + metadata + canonical pairs (HF mirror).
- **Identities/images:** 5,749 identities / 13,233 images (verified from mirror metadata).
- **License:** Original LFW terms are non-commercial research use. The UMass page could not be fetched from here; HF mirror cards are not authoritative licenses.
- **Download (verified):**
  - Repo: `https://huggingface.co/datasets/marcelohaps/lfw` (open, no login)
  - Pairs: `https://huggingface.co/datasets/marcelohaps/lfw/resolve/main/pairs.csv` → HTTP 206, 778,501 bytes
  - Image example: `https://huggingface.co/datasets/marcelohaps/lfw/resolve/main/train/images/008/Martin_Burnham_0001.jpg` → HTTP 206, 26,450 bytes
  - Single-file parquet mirror: `https://huggingface.co/datasets/bitmind/lfw/resolve/main/data/train-00000-of-00001.parquet` → HTTP 206, 188,361,424 bytes (image + filename only, no identity label)
  - Original (unreachable): `http://vis-www.cs.umass.edu/lfw/lfw.tgz`
- **Access:** None on HF. Kaggle copy (`jessicali9530/lfw-dataset`) exists but needs a Kaggle account/API token.
- **Suitability:** Best supplement. Canonical 10-fold protocol: 6,000 pairs (3,000 genuine / 3,000 impostor), 600 pairs per fold (verified in `pairs.csv`; columns include `fold_id`, `is_same`, `image_a_path`, `image_b_path`). Identity labels allow gallery/genuine/impostor splits beyond the pairs. One face per image in the protocol; not a multi-face dataset. No spoofing/PAD data.
- **Recommendation:** **#1** — smallest complete classic benchmark with labels and pairs.

## 2. CPLFW (Cross-Pose LFW)

- **Size:** 170.3 MB (11,648 aligned JPGs + metadata + pairs).
- **Identities/images:** 3,929 identities / 11,648 images (mirror metadata).
- **License:** No explicit license on the authors' page; academic research use, cite the CPLFW technical report.
- **Download (verified):**
  - Repo: `https://huggingface.co/datasets/marcelohaps/cplfw`
  - Pairs: `https://huggingface.co/datasets/marcelohaps/cplfw/resolve/main/pairs.csv` → HTTP 206, 706,123 bytes
  - Official Google Drive: `https://drive.google.com/file/d/1aInOZtuvKkiV-Gtitcv1-daZshL-8PAE/view` → returns HTML confirmation via curl (HTTP 200, text/html); needs `gdown` or a browser. Baidu Pan link needs an account.
- **Access:** None on HF; Google Drive needs a download manager/confirmation.
- **Suitability:** Same 10-fold, 6,000-pair protocol as LFW (3,000 genuine / 3,000 impostor; verified). Images are 112×112 ArcFace-aligned, which suits embedding pipelines. Adds pose variation. Single face per image; no spoofing data.
- **Recommendation:** **#2** — best pose-variation supplement for an aligned-face pipeline.

## 3. CFP-FP (Celebrities in Frontal-Profile)

- **Size:** 86.3 MB ZIP.
- **Identities/images:** 500 identities / 7,000 images (10 frontal + 4 profile per identity).
- **License:** No explicit license on the CFP site; academic research use, cite the CFP paper.
- **Download (verified):** `http://www.cfpw.io/cfp-dataset.zip` → HTTP 206, `Content-Range: bytes 0-0/86312557`. Homepage `http://www.cfpw.io/` responds (HTTP 206).
- **Access:** None.
- **Suitability:** Standard 10-fold frontal/profile verification protocol (3,500 genuine + 3,500 impostor pairs). Good stress test for detection/alignment under profile; profile images are harder for a frontal attendance camera. Single face per image; no spoofing data.
- **Recommendation:** **#3** — tiny, open, and a useful hard-pose benchmark.

## 4. CALFW (Cross-Age LFW)

- **Size:** ~297 MB of files (aligned + raw; HF quota reports 588 MB).
- **Identities/images:** 4,025 identities / 12,174 images per split (aligned and raw contain the same images).
- **License:** No explicit license on the authors' page; academic research use, cite the CALFW paper.
- **Download (verified):**
  - Repo: `https://huggingface.co/datasets/marcelohaps/calfw` (open, no login)
  - Pairs: `https://huggingface.co/datasets/marcelohaps/calfw/resolve/main/pairs.csv` → HTTP 206, 1,192,129 bytes
  - Official Google Drive: `https://drive.google.com/file/d/1_cYgy7VFCy6JqkR8EvOxCVS02jHN1ozm/view` → HTML confirmation via curl; needs `gdown`/browser. Baidu Pan needs an account.
- **Access:** None on HF.
- **Suitability:** 10-fold, 6,000 pairs (3,000 genuine / 3,000 impostor; verified), with aligned and raw image paths. Age-gap variation is useful for attendance systems that must re-identify people across years. Single face per image; no spoofing data.
- **Recommendation:** **#4** — strong age-robustness supplement; larger than the pose sets.

## 5. AgeDB-30

- **Size:** ~180 MB HF mirror; official zip is 1,386,527,957 bytes (~1.39 GB).
- **Identities/images:** ~568 subjects (567 labels in the mirror) / 16,488 images, ages 1–99.
- **License:** Non-commercial research only (iBUG page).
- **Download (verified):**
  - HF mirror: `https://huggingface.co/datasets/marcelohaps/agedb` (open; metadata file → HTTP 206, 2,037,968 bytes). This mirror has images + identity/age metadata but **no verification pairs**.
  - Official: `https://www.dropbox.com/s/mkjsyqytd5lcai9/AgeDB.zip?dl=1` → HTTP 206, `Content-Range: bytes 0-0/1386527957`. The ZIP password must be requested by email from the iBUG authors.
  - Compact alternative: `https://huggingface.co/datasets/caojingtian1216/AgeDB` (166 MB; `archive/jpg.zip` + pickles).
- **Access:** Official Dropbox download is open, but the ZIP password requires emailing the authors. HF mirrors need no login.
- **Suitability:** AgeDB-30 is a standard age-invariant verification protocol (10 folds). Pairs must come from the official archive or be reconstructed from the mirror's identity/age labels. Single face per image; no spoofing data.
- **Recommendation:** **#5** — useful but less turnkey than LFW-family sets.

## 6. UTKFace

- **Size:** 106.6 MB cropped tar (`py97/UTKFace-Cropped`); 1.05 GB full parquet (`nu-delta/utkface`).
- **Identities/images:** No identity labels; ~24 K face images with age (0–116), gender and race annotations.
- **License:** Upstream is research use. The `py97` mirror card says MIT, but that is packaging, not the image rights.
- **Download (verified):**
  - `https://huggingface.co/datasets/py97/UTKFace-Cropped/resolve/main/UTKFace.tar.gz` → HTTP 206, 106,634,631 bytes
  - Kaggle `jangedoo/utkface-new` page responds, but download requires a Kaggle account.
- **Access:** None on HF.
- **Suitability:** **Not suitable for genuine/impostor splits** because there are no identity labels. Useful only for age/demographic robustness, face detection, or preprocessing tests. Single face per image; no spoofing data.
- **Recommendation:** Auxiliary, not a face-recognition benchmark.

## 7. DigiFace-1M

- **Size:** 24.9 GB total (720 K set 14.7 GB in 5 parts; 500 K set 10.2 GB in 3 parts). Each part is 2.9–3.4 GB.
- **Identities/images:** 110 K identities / 1.22 M synthetic images (10 K IDs × 72 imgs; 100 K IDs × 5 imgs).
- **License:** Non-commercial research (Microsoft).
- **Download (verified, all 8 parts HTTP 206):** e.g. `https://facesyntheticspubwedata.z6.web.core.windows.net/wacv-2023/subjects_0-1999_72_imgs.zip` (2,938,553,163 bytes); the other part URLs are in `https://github.com/microsoft/DigiFace1M`.
- **Access:** None.
- **Suitability:** Synthetic but identity-labeled, so identity-disjoint gallery/genuine/impostor splits are easy. Good for extra training or impostor data; not a presentation-attack/spoofing set despite being synthetic. One rendered face per image.
- **Recommendation:** Optional training supplement; download one part, not the full 25 GB.

## 8. CASIA-WebFace

- **Size:** 4.10 GiB official ZIP; 9.53 GB HF parquet mirror.
- **Identities/images:** 10,575 identities / 494,414 images.
- **License:** Research and educational use only; signed agreement with CBSR.
- **Download:**
  - Official: `http://www.cbsr.ia.ac.cn/english/CASIA-WebFace-Database.html` (reachable); ZIP at `/dataset-files/face/CASIA-WebFace/CASIA-WebFace.zip` requires an authorized account after approval.
  - HF mirror: `https://huggingface.co/datasets/SaffalPoosh/casia_web_face` (open; first parquet `data/train-00000-of-00020.parquet` → HTTP 206, 466,412,874 bytes). Mirror has no authoritative license — treat the original terms as applying.
- **Access:** Registration + signed agreement + account for the official copy; none on HF.
- **Suitability:** Training/identity-split data, not a standard verification benchmark. Single cropped faces; no spoofing data.
- **Recommendation:** Only if you need more training identities; use a subset given CPU/RAM limits.

## 9. CelebA (extra candidate, under 2 GB)

- **Size:** 1.41 GB ZIP.
- **Identities/images:** 10,177 identities / 202,599 images, plus attributes.
- **License:** Original CelebA agreement is non-commercial research. The HF mirror states no license.
- **Download (verified):** `https://huggingface.co/datasets/student/celebA/resolve/main/Dataset.zip` → HTTP 206 (1,414,826,162 bytes). Other mirrors: `nielsr/CelebA-faces` (6.95 GB), `huggan/CelebA-faces-with-attributes` (5.57 GB).
- **Access:** None on HF; official Google Drive requires the agreement form.
- **Suitability:** Identity labels support custom gallery/impostor splits; no canonical verification pairs. Aligned single-face crops; no spoofing data.
- **Recommendation:** Auxiliary training/gallery data, license caveat.

## 10. FairFace (extra candidate)

- **Size:** 2.67 GB.
- **Identities/images:** No identity labels; 108,501 images with race/gender/age.
- **License:** CC-BY-4.0 (HF card `HuggingFaceM4/FairFace`).
- **Download:** `https://huggingface.co/datasets/HuggingFaceM4/FairFace` (open).
- **Suitability:** Demographic bias evaluation only; cannot form genuine/impostor splits.
- **Recommendation:** Optional, only for a fairness section.

## 11. VGGFace2

- **Size:** 40.2 GB gated mirror (`ProgramComputer/VGGFace2`, `gated=auto`) or 354 GB open mirror (`logasja/VGGFace2`).
- **Identities/images:** 9,131 identities / ~3.31 M images.
- **License:** Research use under the original VGGFace2 terms. The Oxford page still loads but says download links are no longer available.
- **Download:** `https://huggingface.co/datasets/ProgramComputer/VGGFace2` (accept terms) or `https://huggingface.co/datasets/logasja/VGGFace2` (open, 354 GB). Official: `https://www.robots.ox.ac.uk/~vgg/data/vgg_face2/` (no download links).
- **Suitability:** Training only; identity labels exist. Too large for this project.
- **Recommendation:** Skip.

## 12. MS1M (MS-Celeb-1M, InsightFace recut)

- **Size:** 58 GB (`LSIbabnikz/ms1mv2_wds`; first shard → HTTP 206, 1,100,369,920 bytes).
- **Identities/images:** ~85 K identities / ~5.8 M images (MS1MV2).
- **License:** InsightFace research agreement; HF mirror has no authoritative license.
- **Download:** Official distribution through InsightFace (agreement required; `https://insightface.ai/datasets` returned 404 during this check). Mirror: `https://huggingface.co/datasets/LSIbabnikz/ms1mv2_wds` (open).
- **Suitability:** Large-scale training only. Too large for this project.
- **Recommendation:** Skip.

---

## Ranking for this project

1. **LFW** — 190 MB, full labels + canonical 6,000-pair protocol.
2. **CPLFW** — 170 MB, aligned 112×112, same 6,000-pair protocol, pose variation.
3. **CFP-FP** — 86 MB, direct ZIP, frontal/profile stress test.
4. **CALFW** — 297 MB, aligned + raw, age variation, same 6,000-pair protocol.
5. **AgeDB-30** — ~180 MB mirror / 1.39 GB official; age variation, pairs only in the official archive.
6. **DigiFace-1M** (one 2.9–3.4 GB part) — synthetic identity-labeled training/impostor data.
7. **CASIA-WebFace** (subset) — 9.5 GB mirror; extra training identities with a license caveat.
8. **CelebA** — 1.41 GB; identity labels but no canonical protocol.
9. **UTKFace** — auxiliary demographic/age robustness only, no identities.
10. **FairFace** — fairness evaluation only.
11. **VGGFace2** and 12. **MS1M** — too large for the CPU/6 GB RAM/72 GB disk setup.

**Practical pick for a 6 GB-RAM CPU machine:** LFW + CPLFW + CFP-FP (≈ 450 MB total) gives general, cross-pose and cross-profile verification with standard genuine/impostor pairs; add CALFW if age robustness matters. All are single-face, bona fide images; for spoofing/PAD evaluation you would need a separate presentation-attack dataset (e.g. CASIA-FASD or CelebA-Spoof).
