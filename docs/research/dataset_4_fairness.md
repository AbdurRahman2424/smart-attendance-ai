# Fairness-oriented face datasets: availability and suitability

Checked from this machine on **2026-12-08** (CPU-only, 6 GB RAM, 72 GB disk, slow network). **No dataset was downloaded.**

Probe used for each direct file:

```bash
curl -sL -o /dev/null -w '%{http_code} %{size_download}' --max-time 25 -r 0-0 <url>
```

`206 1` means the URL is reachable and the server honoured the one-byte range request. `200 <bytes>` for a Google Drive link means the HTML folder/page was reachable, not that a dataset file was transferred. `404` means the link is dead. Sizes below come from repository metadata or `HEAD`, not from downloading the data.

## Ranking for this project

1. **FairFace** - best easy fairness audit for race/gender/age attributes.
2. **BFW** - best directly usable verification-fairness set (race x gender), no login.
3. **UTKFace** - very easy secondary age/gender/ethnicity check.
4. **RFW** - strong race-balanced verification benchmark, but email/password gated.
5. **CelebA** - easy mirror, but only gender/age proxies; no race or skin tone.
6. **Chicago Face Database** - high-quality controlled stimuli, but terms forbid facial-recognition use.
7. **DiveFace** - excellent balanced labels, but the images are not currently obtainable.
8. **FFHQ** - unlabeled, huge, and explicitly not for face-recognition development.

## Dataset notes

### 1. FairFace (recommended)

- **Size / images:** HF config `0.25` is **563 MB** (86,744 train + 10,954 validation); config `1.25` is **2.10 GB**. The paper describes about **108.5k** images. Images are cropped/aligned faces.
- **Attributes:** race (7 categories), gender (2), age (9 bins from 0-2 to 70+). No identity labels and no validated skin-tone scale - "race" is an annotator category, not skin tone.
- **License / restrictions:** **CC BY 4.0** (attribution). Underlying images were collected from YFCC/Flickr; a photo licence is not consent for face recognition.
- **Access:** No login on Hugging Face. Official Google Drive links are in the FairFace README and may hit Drive quotas.
- **URLs checked:**
  - Official repo: <https://github.com/joojs/fairface>
  - Official images (Drive page): <https://drive.google.com/file/d/1Z1RqRo0_JiavaZw2yzZG6WETdZQ8qX86/view?usp=sharing> -> `200 82185`
  - HF dataset: <https://huggingface.co/datasets/HuggingFaceM4/FairFace>
  - <https://huggingface.co/datasets/HuggingFaceM4/FairFace/resolve/main/0.25/validation-00000-of-00001-951dbd63c8724ee1.parquet> -> `206 1`
  - <https://huggingface.co/datasets/HuggingFaceM4/FairFace/resolve/main/0.25/train-00000-of-00002-d405faba4f4b9b85.parquet> -> `206 1`
  - <https://huggingface.co/datasets/HuggingFaceM4/FairFace/resolve/main/0.25/train-00001-of-00002-dd3cb68164727418.parquet> -> `206 1`
- **Suitability:** Best immediate option for subgroup fairness analysis of an attribute model or demographic classifier: balanced race/gender, age bins, small enough for 6 GB RAM. It is **not** an identity-verification benchmark, so it cannot directly estimate false-match/false-non-match rates of an attendance recognizer. Useful for pretraining an attribute head, not for training a face-recognition backbone from scratch.

### 2. BFW (Balanced Faces in the Wild)

- **Size / images:** **1.45 GB** zip (`content-length: 1,448,959,670`); 100 identities x 25 images = about **2,500 images**, balanced across **8 subgroups** (4 ethnicity x 2 gender), with verification pairs and metadata.
- **Attributes:** ethnicity (Asian, Black, Indian, White), gender, identity, genuine/impostor pair labels. Age is not in the documented pair table.
- **License / restrictions:** Code is **BSD-3-Clause**. Images are VGGFace2-derived, so treat them as **research/non-commercial only**; the repo does not state a separate data licence. Check IEEE DataPort terms if using that route.
- **Access:** Dropbox link, no login. IEEE DataPort alternative may require an account.
- **URLs checked:**
  - Repo: <https://github.com/visionjo/facerec-bias-bfw>
  - <https://www.dropbox.com/scl/fi/5gindh41lrw8j7bgyv9mq/BFW-Release.zip?rlkey=k7kf4knhm18qi3be661m8qmo4&st=w5k6o36d&dl=1> -> `206 1`
  - IEEE DataPort: <https://ieee-dataport.org/documents/balanced-faces-wild>
- **Suitability:** Best of these for a **verification-level fairness check**: per-subgroup false match/false non-match rates at a fixed threshold, and threshold-shift analysis. Small, so it is for evaluation and comparison, not pretraining.

### 3. UTKFace

- **Size / images:** HF zip is **133 MB** (`132,729,356` bytes), over **20k** images. The original release also offers aligned/cropped faces (107 MB), in-the-wild faces (1.3 GB) and 68-point landmarks (12 MB).
- **Attributes:** age (continuous, 0-116), gender, race/ethnicity (5 classes in the original: White, Black, Asian, Indian, Other), plus image filename/metadata.
- **License / restrictions:** **Non-commercial research only.** Includes images of minors; handle accordingly.
- **Access:** No login on HF. The official page is up, but its "Aligned & Cropped" Google Drive folder returned `404` when checked; the HF mirror is the reliable route.
- **URLs checked:**
  - Official page: <https://susanqq.github.io/UTKFace/>
  - <https://huggingface.co/datasets/nlphuji/utk_faces>
  - <https://huggingface.co/datasets/nlphuji/utk_faces/resolve/main/utk_faces_images.zip> -> `206 1`
  - <https://huggingface.co/datasets/nlphuji/utk_faces/resolve/main/utk_dataset_metadata.csv> -> `206 1`
  - Dead aligned Drive folder: <https://drive.google.com/drive/folders/0BxYys69jI14kU0I1YUQyY1ZDRUE?usp=sharing> -> `404 1655`
- **Suitability:** Quick external subgroup check for age/gender/ethnicity, with small group counts in places. No identity labels, so not for verification fairness or face-recognition training. Good for a secondary robustness table, not a primary benchmark.

### 4. RFW (Racial Faces in the Wild)

- **Size / images:** Four test subsets (Caucasian, Asian, Indian, African), each about **3,000 identities** and **6,000 verification pairs**; roughly **12k identities / 24k pairs** total. Exact archive size is not public until access is granted.
- **Attributes:** race subset, identity, pair labels. A third-party repo adds gender/age annotations, but not images.
- **License / restrictions:** **Non-commercial research only**; no reproduction, redistribution, or commercial exploitation. Permission is to use, not distribute.
- **Access:** Email Ms. Mei Wang from an institutional address, agree to the terms, and receive a password. No public direct file URL.
- **URLs checked:**
  - Official page: <http://www.whdeng.cn/RFW/index.html>
  - Test/download instructions: <http://www.whdeng.cn/RFW/testing.html> -> `206 1`
  - Licence text: <http://www.whdeng.cn/RFW/Training%EF%BC%88%E6%AD%A3%E5%BC%8F%E7%89%88%EF%BC%89/license.html>
  - Gender/age labels only: <https://github.com/gsarridis/rfw-gender-age>
- **Suitability:** Strong race-balanced verification benchmark for comparing a pretrained recognizer across four race groups. Gated access and test-only design make it a later-stage choice, not a pretraining set.

### 5. CelebA

- **Size / images:** **202,599** celebrity images of **10,177** identities, 40 binary attributes, 5 landmarks. HF image mirror is **1.39 GB** across three Parquet shards; annotations are separate.
- **Attributes:** 40 attributes including `Male` and `Young`; no race or skin-tone group label. `Pale_Skin` is an attribute, not a validated skin-tone scale.
- **License / restrictions:** **Non-commercial research purposes only**, under the official agreement. HF mirrors inherit the original terms even though they have no click-through gate.
- **Access:** Official Google Drive folders after accepting the agreement; HF mirror without login.
- **URLs checked:**
  - Official page: <http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html>
  - Images folder: <https://drive.google.com/drive/folders/0B7EVK8r0v71pWEZsZE9oNnFzTm8?resourcekey=0-5BR16BdXnb8hVj6CNHKzLg&usp=sharing> -> `200 342744`
  - Annotations folder: <https://drive.google.com/drive/folders/0B7EVK8r0v71pQ3NzdzRhVUhSams?resourcekey=0-Kpdd6Vctf-AdJYfS55VULA&usp=sharing> -> `200 346234`
  - HF images: <https://huggingface.co/datasets/nielsr/CelebA-faces>
  - <https://huggingface.co/datasets/nielsr/CelebA-faces/resolve/main/data/train-00000-of-00003.parquet> -> `206 1`
- **Suitability:** Usable for gender/age-proxy fairness and attribute/identity pretraining, but **not** for race or skin-tone fairness. The lack of demographic ground truth is a serious limitation for this project.

### 6. Chicago Face Database (CFD)

- **Size / images:** Full **CFD 3.0.1 is about 1.7 GB** (CFD image set + CFD-MR + CFD-INDIA). Norming data alone is **724 KB**. Exact image count is not stated on the download page.
- **Attributes:** Standardized portrait photographs with norming ratings including race, gender, age and many social-perception dimensions.
- **License / restrictions:** Free for **non-commercial scientific research only**. Requires a form with name, email, university affiliation and research description. Material may not be republished without consent, and the terms explicitly prohibit attempts to identify depicted individuals, including use in facial-recognition software.
- **Access:** Web form for the full database; norming data and measurement guide are direct.
- **URLs checked:**
  - Download page/form: <https://www.chicagofaces.org/download/>
  - <https://www.chicagofaces.org/cfd_public/cfd301norms.zip> -> `206 1`
- **Suitability:** Good for a controlled human-perception or attribute-norming study, but **not suitable for a face-recognition attendance system** under its terms. Small and not a training corpus.

### 7. DiveFace

- **Size / images:** **24k identities**, six balanced classes (4k each), average 5.5 images per identity, minimum 3, **over 150k images**. Annotation files total about **6 MB**.
- **Attributes:** gender (2) x ethnicity (3) = 6 classes, plus identity. No age.
- **License / restrictions:** Non-commercial research; downloading implies the same non-commercial conditions as MegaFace. MegaFace is no longer distributed.
- **Access:** Annotations and generation script are on GitHub; the images require MegaFace, so there is currently **no usable image download**. The authors say they intend to add images from the original Flickr 100M source.
- **URLs checked:**
  - Repo: <https://github.com/BiDAlab/DiveFace>
  - Annotation example: <https://raw.githubusercontent.com/BiDAlab/DiveFace/master/files/Group1_Female.txt> -> `206 1`
  - Generation script: <https://github.com/BiDAlab/DiveFace/blob/master/create_diveface.py>
- **Suitability:** The best label design here for balanced recognition-fairness analysis (6 groups, identity labels), but **not fetchable as a full dataset right now**. Do not plan the project around it.

### 8. FFHQ (Flickr-Faces-HQ)

- **Size / images:** **70,000** 1024x1024 images. Full 1024px images are **89.1 GB**; 128px thumbnails are **1.95 GB**; metadata JSON is **255 MB**; the whole release is multi-TB.
- **Attributes:** None. No race, gender, age or identity labels.
- **License / restrictions:** Dataset and metadata are **CC BY-NC-SA 4.0**; individual Flickr images have permissive CC/PD licences. The authors explicitly say it is **not intended for development or improvement of facial recognition technologies**.
- **Access:** Google Drive, no login but quota-prone; official download script handles checksums and retries.
- **URLs checked:**
  - Repo: <https://github.com/NVlabs/ffhq-dataset> -> `206 1`
  - Thumbnails folder: <https://drive.google.com/open?id=1tg-Ur7d4vk1T8Bn0pPpUSQPxlPGBlGfv> -> `200 977160`
  - 1024px images folder: <https://drive.google.com/open?id=1tZUcXDBeOibC6jcMCtgRRz67pzrAHeHL> -> `200 773944`
- **Suitability:** Generative-model pretraining or image-quality experiments only. With no demographic labels and an explicit FR restriction, it is unsuitable for this project's fairness check. Full images also exceed the comfortable disk budget.

## Hugging Face-hosted face datasets

Hugging Face is the easiest transport for **FairFace** (official CC BY 4.0), **UTKFace** (unofficial mirror; original non-commercial terms still apply), and **CelebA images** (mirror; original agreement still applies). Public HF repos need no login, but "public" is not consent and does not create a new licence. Do not use an HF mirror to bypass a gated agreement.

## Three easiest to fetch right now (slow network, no login)

1. **UTKFace** - 133 MB, one ZIP plus metadata CSV, HF range check `206 1`.
2. **FairFace** - 563 MB for the full `0.25` config, or 63 MB for validation only; all three HF files checked `206 1`.
3. **BFW** - 1.45 GB, one Dropbox ZIP, range check `206 1`.

A close alternative is the **CelebA** HF image mirror at 1.39 GB (`206 1`), but it is less useful for race fairness. The Chicago **norming data** is only 724 KB and is the easiest file overall, but it is not the image dataset.

## Privacy and ethics for the attendance project

- These are biometric data about identifiable people. A public download is **not** consent for attendance tracking. Use only under an approved protocol, with notice/consent and an opt-out alternative, and do a privacy impact assessment.
- Do not use datasets containing minors (FairFace and UTKFace include children) to build an attendance system. Do not use Chicago CFD in facial recognition at all - its terms forbid it.
- Treat CelebA, BFW, RFW and DiveFace as research evaluation only, not as production enrolment data. RFW and DiveFace derive from scraped celebrity corpora (MS-Celeb-1M/MegaFace) whose consent and redistribution status is contested.
- Store embeddings rather than raw images where possible, encrypt them, limit access, set a deletion date, and do not commit images or embeddings to the course repo.
- Report subgroup sample counts and confidence intervals. A small group with a dramatic error rate is not a reliable fairness finding.

**Bottom line:** start with **FairFace `0.25` validation** plus **UTKFace** for an easy attribute-level fairness audit, and add **BFW** if you need verification-level (identity-pair) fairness. Request **RFW** only if you need a race-only benchmark and can wait for access. Skip **FFHQ** and **DiveFace**; use **CelebA** only for gender/age proxies; do not use **Chicago CFD** for face recognition.
