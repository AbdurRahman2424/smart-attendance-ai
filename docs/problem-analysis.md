# Problem Analysis, Stakeholders and Threat Model

## 1. Formal problem definition

**Input:** a batch of 2-3 classroom photos `I = {i1..in}` taken from a phone, plus the
enrolled class roster `R = {(student_id, template)}`.

**Output:** per enrolled student a decision in `{present, absent, flagged}`, where
`flagged` means the system refuses to decide and a human must review. Plus a
timestamped record per `present` student and a review queue for undecided faces.

**Success metrics (measurable):**
1. Recognition FAR / FRR / EER on held-out probes (open-set, with unknowns present).
2. Identification precision / recall / F1.
3. Liveness APCER per attack type and BPCER.
4. Latency per face (target <= 2 s on CPU) and per session.
5. Fairness: metric spread across subgroups (skin tone, gender, glasses) where labels allow.

**Failure costs:**
| Failure | Cost |
|---|---|
| False accept (wrong student marked present) | attendance fraud, trust loss, grade disputes |
| False reject (real student marked absent) | student penalized unfairly, manual appeal, teacher time |
| Spoof accepted | proxy marking, the exact problem the system claims to solve |
| Data breach | irreversible biometric harm, legal exposure |
| Slow system | queue at the door, teachers abandon it |

Attendance is not safety-critical, but the false-reject cost is personal, so every
automatic decision must be appealable.

## 2. Stakeholders

| Stakeholder | Wants | Fears |
|---|---|---|
| Students | fast, fair marking; no queues | misrecognition, privacy loss, no appeal path |
| Teacher | reliable list, low effort, easy corrections | fakes, long processing, disputes |
| Administration | policy compliance, audit trail | legal risk, deployment cost |
| Security staff | no proxy entry | camera blind spots |
| Data protection officer | consent, minimization, retention limits | breach of biometric data |
| Developers (us) | accurate, demonstrable system | overfitting to clean data, hidden bias |

## 3. Threat model

Assets: face templates, attendance records, raw photos (never stored by design).
Entry points: enrollment photos, class photos uploaded by teacher, admin UI, database file.

| Attack | Likelihood | Impact | Mitigation in this system |
|---|---|---|---|
| Printed photo held to camera | High | High | liveness gate (texture + CNN) before recognition |
| Phone screen replay (still) | High | High | CNN liveness; moire/FFT cues in texture strategy |
| Video replay | Medium | High | CNN liveness; (challenge-response not implemented) |
| Mask / disguise | Low | Medium | flag low-confidence instead of guessing |
| Enrollment fraud (someone else's photos) | Medium | High | consent + supervised enrollment by teacher |
| Database theft | Medium | Critical | embeddings only, encrypted with a key stored outside the DB, audit log |
| Insider access / misuse | Medium | High | optional admin key, audit trail, retention purge |
| Proxy marking by a classmate | High | Medium | liveness + open-set rejection |

## 4. Assumptions and limits

1. Students consent; the class roster exists and is correct.
2. Photos are taken from the front of the room, faces at least ~40 px.
3. One session per course per day (the database enforces uniqueness).
4. The system **assists**, never replaces, the teacher's judgement.
5. Known limits: extreme angles, heavy occlusion, identical twins, very low light;
   demographic bias cannot be fully measured with a small local dataset.
6. Liveness is a moving target: a determined attacker with a 3D mask is out of scope.
