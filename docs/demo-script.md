# Demo Script (recorded, 8-10 minutes)

Record in this order. Keep the terminal visible for at least one segment.

## 0:00 - 0:30 Introduction
- Who we are, one sentence on the problem: manual attendance is slow and proxy marking is easy.
- What you'll show: enroll -> mark from class photos -> review -> CSV export -> spoof attempt.

## 0:30 - 1:30 Architecture
Show the pipeline diagram (README):
phone browser -> React UI -> FastAPI -> YOLO-face -> liveness -> FaceNet -> cosine match -> SQLite.
Say: "embeddings only, no raw photos are stored, templates are encrypted."

## 1:30 - 3:00 Enrollment
1. Open the Students tab on the phone.
2. Add two students.
3. Upload 10+ photos each (show the file picker).
4. Point out the template count going up.

## 3:00 - 5:30 Mark attendance
1. Go to Mark, enter the course, pick 2-3 class photos.
2. Submit and show the session result: marked names, flagged count.
3. Show Records: timestamps and confidence.
4. Show the duplicate protection: run the same photos again -> "already marked".

## 5:30 - 7:00 Admin review
1. Open Review: show flagged faces with scores.
2. Identify one face, confirm.
3. Dismiss another.
4. Download the CSV.

## 7:00 - 9:00 Live spoofing attempt (required)
1. Hold a printed photo of an enrolled student to the camera and upload it.
   Expected: flagged as spoof, NOT marked.
2. Show the same face on a phone screen and try again.
   Expected: flagged (or at least not silently accepted) - be honest about the result.
3. Show a real face being accepted.
4. State the measured numbers: print-attack APCER ~30% at threshold 0.5,
   ~15% at 0.7, texture strategy 100%.

## 9:00 - 10:00 Results + recommendation
- Flash the numbers table (EER 5.3%, FAR 0 at threshold 0.6, 0/80 impostors accepted,
  156 ms/face CPU).
- One sentence on deployment: "deploy with conditions" - liveness on, human review,
  retention limits, consent, manual fallback.
- Mention one limitation: 5 enrolled volunteers, small spoof set, fairness needs more data.
