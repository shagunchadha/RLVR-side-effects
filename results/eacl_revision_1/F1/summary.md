# F1 capability control: summary (registration amendment 18, F1)

**Status: done** (Nov 28 – Dec 1, 2026). All 15 units: SFT, DPO and RLVR × MATH-500, AIME 2024, AIME 2025, IFEval and IFBench. Generated on two RTX PRO 6000 lanes (vLLM 0.31.0, the F0b-validated fast path), at 32,768 new tokens, with every capped generation continued to a total context of 65,536.

- Scoring: `exp/analysis/f1_summary.py`.
- Full tables: `scores_so_far.md`.
- Per-item scores: `per_item_scores.json`.
- Raw shards: `<owner>/rlvr-se-runs`, under `runs/eacl_revision_1/F1/`.

## 1. Control: our numbers vs the developers'

The comparison is like for like with the developers' setup: Minerva flex for maths and prompt-level loose for IF, at 32,768 tokens. Flag rule: |gap| > 5 points.

| checkpoint | benchmark | ours @32K [95% CI] | developers | gap |
|---|---|---|---|---|
| SFT | MATH-500 | 94.2 [92.3, 95.9] | 94.4 | −0.2 |
| SFT | AIME 2024 | 71.0 [57.8, 83.1] | 69.6 | +1.4 |
| SFT | AIME 2025 | 58.1 [45.1, 71.1] | 57.6 | +0.5 |
| SFT | IFEval | 78.2 [75.2, 81.1] | 77.9 | +0.3 |
| SFT | IFBench | 30.3 [25.9, 34.9] | 30.0 | +0.3 |
| DPO | MATH-500 | 92.7 [90.7, 94.5] | 92.4 | +0.3 |
| DPO | AIME 2024 | 73.9 [60.8, 85.6] | 74.6 | −0.7 |
| DPO | AIME 2025 | 65.7 [52.1, 78.4] | 62.7 | +3.0 |
| DPO | IFEval | 75.5 [72.2, 78.7] | 75.9 | −0.4 |
| DPO | IFBench | 27.1 [22.6, 31.7] | 28.3 | −1.2 |
| RLVR | MATH-500 | 95.1 [93.3, 96.8] | 95.1 | +0.0 |
| RLVR | AIME 2024 | 73.8 [60.3, 85.9] | 71.6 | +2.2 |
| RLVR | AIME 2025 | 62.6 [49.5, 75.0] | 64.6 | −2.0 |
| RLVR | IFEval | 86.5 [84.2, 88.8] | 88.2 | −1.7 |
| RLVR | IFBench | 43.1 [38.4, 47.9] | 41.6 | +1.5 |

**F1 succeeds as a control.** Every cell is within 3.0 points of the developers' numbers, so no cell is flagged and no investigation was needed.

## 2. Primary contrasts: paired RLVR − DPO, per benchmark

Each item's score is the mean over its samples (avg@32 for AIME). The paired bootstrap is over items (10,000 resamples, seed 20261024, per-label generator), and the Wilcoxon test is computed on the same item differences. Maths uses the primary metric, math-verify at 65,536; IF uses prompt-level loose.

| benchmark | RLVR − DPO (points) | n | Wilcoxon p |
|---|---|---|---|
| MATH-500 | **+2.1 [+0.9, +3.3]** | 500 | 0.0005 |
| AIME 2024 | −0.5 [−4.1, +2.5] | 30 | 0.79 |
| AIME 2025 | −2.7 [−6.7, +1.2] | 30 | 0.11 |
| Pooled maths (item-weighted; 500 of its 560 items are MATH-500) | +1.7 [+0.6, +2.9] | 560 | 0.001 |
| IFEval | +11.2 [+8.5, +13.8] | 541 | < 1e-14 |
| IFBench | +15.9 [+12.2, +19.8] | 300 | < 1e-13 |

The cross-check metric at 32K (Minerva flex / prompt-level loose) gives the same signs and verdicts:

| benchmark | RLVR − DPO at 32K (points) |
|---|---|
| MATH-500 | +2.4 [+1.2, +3.6] |
| AIME 2024 | −0.1 [−3.2, +2.9] |
| AIME 2025 | −3.1 [−7.0, +0.8] |
| Pooled maths | +2.0 [+0.9, +3.1] |
| IFEval | +11.0 [+8.3, +13.7] |
| IFBench | +16.0 [+12.3, +19.7] |

Secondary contrast, DPO − SFT (confounded, descriptive), at 65K:

| benchmark | DPO − SFT (points) |
|---|---|
| MATH-500 | −1.7 [−2.9, −0.5] |
| AIME 2024 | +4.7 [+2.2, +7.4] |
| AIME 2025 | +8.5 [+4.3, +13.2] |
| Pooled maths | −0.8 [−1.9, +0.4] |
| IFEval | −2.8 [−5.3, −0.2] |
| IFBench | −3.1 [−6.1, −0.2] |

## 3. Paper claim at stake: CONTRADICTED on MATH-500

The claim is "RLVR is no better at hard maths than its DPO parent." By the registered rule it is contradicted if any one of AIME25, AIME24 or MATH-500 has a 95% CI for RLVR − DPO above 0.

| benchmark | RLVR − DPO 95% CI | verdict |
|---|---|---|
| MATH-500 | [+0.9, +3.3] | **above 0: contradicted** |
| AIME 2024 | [−4.1, +2.5], includes 0 | not contradicted: no evidence that RLVR is better; an RLVR advantage of up to 2.5 points is not ruled out |
| AIME 2025 | [−6.7, +1.2], includes 0 (point estimate favours DPO) | not contradicted: no evidence that RLVR is better; an RLVR advantage of up to 1.2 points is not ruled out |

- **The developers see the same gap.** Their published numbers have RLVR 2.7 points above DPO on MATH-500 (95.1 vs 92.4).
- **The effect is small and near the ceiling.** All three checkpoints score 94–96 with math-verify.
- **RLVR looks like it is recovering ground DPO lost**, not going beyond SFT. DPO is 1.7 points below SFT on MATH-500, and RLVR (96.4) is close to SFT (95.9).
- **The PI was flagged on Nov 30.** The paper wording decision is deferred (`docs/eacl_revision_1/known_issues.md`), and no paper text has been changed.

## 4. Truncation

Capped at 32,768: 0.4–13.3% of generations per unit. Still capped at 65,536 (unresolved; kept and scored as they stand):

| benchmark | SFT | DPO | RLVR |
|---|---|---|---|
| AIME 2024 | 18 / 960 | 5 / 960 | 9 / 960 |
| AIME 2025 | 15 / 960 | 2 / 960 | 6 / 960 |
| MATH-500 | 3 / 1500 | 0 / 1500 | 0 / 1500 |
| IFEval | 71 / 1623 | 8 / 1623 | 23 / 1623 |
| IFBench | 54 / 900 | 11 / 900 | 28 / 900 |

- SFT runs on without finishing on IF prompts far more often than DPO or RLVR (4.4% and 6.0% unresolved).
- Continuation changed no verdict: every 65K contrast has the same sign and the same CI-excludes-0 status as its 32K counterpart.

## 5. Deviations and notes

| topic | what was done |
|---|---|
| AIME 2025 source | The developers' OLMES file (`allenai/aime-2021-2025` @ `73e1eba7`), not `MathArena/aime_2025` (PI, Nov 27; registration note of Nov 28). |
| IFBench checker | Main @ `c94da020` is primary; head is reported alongside. They differ by at most 1.0 point per cell (RLVR 43.1 main vs 44.1 head). |
| Continuation seed | Continuation uses seed 1,000,000 + the original seed (disclosed in the job docstring and configs). |
| Lost work | Sandbox reclaims and planned relaunches cost only the generations in flight; every unit resumed from saved progress. |
| Lane order | The lane order was changed by the PI on Nov 28 (DPO and RLVR AIME first, SFT AIME last). |
