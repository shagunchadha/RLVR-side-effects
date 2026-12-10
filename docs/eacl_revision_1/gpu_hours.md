# Revision GPU-hours: notebook time, upper bound (Dec 11, 2026)

For paper_v2, Appendix "Implementation and Compute" (writing-pass item 52). Requested by the PI on Dec 11: estimate from the notebook start, end and relaunch times in both status files, as "about N GPU-hours of notebook time (upper bound)".

## Method

- One notebook = one GPU (RTX PRO 6000), so notebook hours = GPU-hours.
- Sources: `docs/eacl_revision_1/status.md` (Think) and `docs/eacl_revision_1_instruct/status.md` on `eacl_revision_1_instruct` (Instruct). Times are IST.
- Each lane is counted from the start of its first notebook in a stretch of work to its final queue end or sandbox end.
- A gap is subtracted only when the status files give both of its ends (a sandbox that had ended, and the relaunch). Gaps with an unknown end (the overnight deaths of Nov 28, the relaunches of Nov 30 and Dec 1–2) are counted as notebook time.
- Idle time inside a notebook (setup, scoring waits, an empty queue before reclaim) is counted.
- So the total is an upper bound on GPU time actually used.
- Where a start time is not recorded, the earliest time in the logs is used. For phase 1 this is the F0b job commit at 20:52 on Nov 27. For Dec 1 it is 15:45, just before the first job started at 15:58.

## Sessions

| phase | lane | from | to | gaps subtracted | hours |
|---|---|---|---|---|---|
| 1 | N2 | Nov 27 20:52 | Dec 1 10:48 (F1 queue end) | planned break Nov 29 12:40–14:11 | 84.4 |
| 1 | N6 | Nov 27 20:52 | Dec 1 05:55 (F1 queue end) | planned break Nov 29 12:40–14:11 | 79.5 |
| 2 | N2 | Dec 1 15:45 | Dec 3 19:05 (handover to Instruct) | — | 51.3 |
| 2 | N6 | Dec 1 15:45 | Dec 3 20:35 (12-h limit, then handover) | Dec 2 15:20–16:15; Dec 3 04:31–08:33 | 47.9 |
| 3 | N2 | Dec 3 19:20 | Dec 4 13:22 (handover to Think) | Dec 4 07:41–07:46 | 18.0 |
| 3 | N2 | Dec 4 22:40 | Dec 5 09:50 (queue end) | Dec 5 01:37–02:00 | 10.8 |
| 3 | N6 | Dec 3 22:05 | Dec 5 09:08 (queue end) | Dec 4 10:08–12:55; Dec 4 23:09–23:39 | 31.8 |
| 4 | N2 | Dec 4 13:36 | Dec 4 22:40 (B4 base, M2 rescoring) | — | 9.1 |
| 4 | N2 | Dec 5 17:10 | Dec 6 05:05 (sandbox died) | — | 11.9 |
| 4 | N2 | Dec 6 10:10 | Dec 6 12:15 (B4 Math part 1 done) | — | 2.1 |
| 4 | N6 | Dec 5 17:10 | Dec 6 06:48 (B4 Math part 2 done) | — | 13.6 |

## Sum by phase

| phase | work | GPU-hours (upper bound) |
|---|---|---|
| 1 | Validation of the fast path and full-budget capability (F0b, F1), Nov 27 – Dec 1 | 163.9 |
| 2 | Sycophancy and the mixed-domain model (F4), engine checks and the larger intervention test (F2), continuations (F3), CKA intervals (F5), Dec 1–3 | 99.2 |
| 3 | Instruct replication, Dec 3–5 | 60.5 |
| 4 | Continuations of the base and Math RL-from-base models, and the cross-scoring rerun, Dec 4–6 | 36.7 |
| | **Total** | **360.4** |

Think revision: 299.8 h (phases 1, 2 and 4). Instruct replication: 60.5 h. The submitted experiments: about 70 GPU-hours (as submitted).

Phase 1 is the largest. The F0b projection for F1 alone was about 82 GPU-h. Phase 1 also includes F0b, the slow long AIME generations (290–355 tok/s, not the projected ~510), work redone after the sandbox deaths, and idle time before F1's last units.
