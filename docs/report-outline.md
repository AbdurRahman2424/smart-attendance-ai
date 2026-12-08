# Report Outline (12-18 pages) - mapped to the 100-mark rubric

| Section | Pages | Rubric | Evidence we have / to add |
|---|---|---|---|
| 1. Introduction & problem analysis | 1.5-2 | Problem analysis 15 | Formal problem: input = class photo(s); output = per-student present/absent/flagged. Stakeholders + threat model table. |
| 2. Dataset & ethics | 1.5-2 | Data 10 | LFW (100 identities eval), CASIA-FASD (liveness), own classroom photos (5 volunteers), consent form. Counts table from `docs/dataset.md`. |
| 3. System design | 3-4 | Design 20 | Architecture diagram. Decisions: YOLO-face detection, FaceNet 512-d, cosine + threshold + margin, liveness gate before recognition, embeddings encrypted in SQLite, no raw photos stored. |
| 4. Implementation | 2 | Implementation 15 | FastAPI + React. API table, DB schema, review queue, CSV export, retention purge, audit log. |
| 5. Experiments & evaluation | 4-5 | Evaluation 20 | FAR/FRR/EER + ROC/DET (`reports/`), open-set precision/recall/F1, APCER/BPCER per attack type for texture vs CNN, latency, ablations (liveness on/off, threshold sweep), fairness by subgroup, failure cases. |
| 6. Critical discussion | 2 | Discussion 10 | Operating point choice, deploy / deploy-with-conditions / don't deploy, privacy & legal, bias, manual fallback + appeals, limitations. |
| 7. Conclusion & future work | 0.5 | - | |
| 8. Appendices | 1-2 | Report 10 | README, reproduction steps, contributions, consent template, demo script. |

## Core numbers to fill in

1. Verification: EER, FAR, FRR at the chosen threshold (from `reports/eval.json`).
2. Identification: precision, recall, F1; impostor false-accept rate.
3. Liveness: APCER per attack type, BPCER, texture vs CNN.
4. Latency: mean / p95 ms per image on your laptop.
5. Ablation: with vs without liveness gate; threshold sweep table.

## Operating point justification (the key paragraph)

State your chosen threshold and margin, then defend them: e.g. "threshold 0.60 gives
FAR x% and FRR y%. For attendance, a false accept has higher cost than a false reject
(proxy marking vs a 2-second manual confirmation), so we biased toward lower FAR...".
This is exactly what the assignment asks for in section 4.3.

## Deployment recommendation template

Recommend **deploy with conditions** unless results clearly say otherwise:
- conditions: liveness always on, manual review of flagged faces, retention <= 30 days,
  consent + deletion process, manual fallback for rejects.

## Known limitations to state honestly

1. Only 5 enrolled volunteers vs the assignment's 30-50 ideal (compensated with LFW).
2. LFW is posed/decent quality; classroom photos are much harder.
3. Liveness CNN trained on CASIA print attacks - screen/replay attacks may transfer poorly.
4. Fairness analysis limited by dataset demographics.
