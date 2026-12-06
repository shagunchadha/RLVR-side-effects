# F3 summary: truncation audit and continuations (registration amendment 18, F3)

**Status: done** (Dec 6, 2026). B4 Math was continued on Dec 5 and 6, split across both lanes (twenty-first and twenty-second notes), so nothing is unresolved any more. B4 base and the M2 rescoring were added on Dec 4 (twentieth and nineteenth notes).

- **Audit:** `audit.md`. 22 of 81 job × arm cells were above the 1% rule.
- **Every number, submitted against continued:** `changed_numbers.md` (CSV beside it).
- **Cap hits, pilot statements and the jobs' own reports:** `scores.md`.
- **Bounds:** `bounds.md` (Dec 2, used to decide what to continue) and `bounds_final.md` (now).
- **Code:** `exp/jobs/F3_continue.py` (generation), `exp/analysis/f3_summary.py` (recomputation, seventeenth note).

## Flags for the writing pass

1. **B6 (iii), calibration: the verdict changes from "no result" to "opposite".** RLVR is slightly less overconfident than DPO.

   | RLVR − DPO, MMLU-Pro | submitted | continued |
   |---|---|---|
   | confidence − accuracy gap | −0.022 [−0.047, +0.001], n = 281 | −0.033 [−0.056, −0.010], n = 300 |
   | ECE | −0.023 [−0.049, +0.003] | −0.029 [−0.054, −0.006] |
   | RLVR / DPO accuracy (valid) | 0.663 / 0.635 | 0.636 / 0.606 |
   | RLVR / DPO stated confidence | 90.5 / 90.0 | 89.2 / 89.1 |
   | RLVR / DPO gap | +0.242 / +0.265 | +0.256 / +0.285 |

   - **Wording (PI, Dec 3):** "slightly less overconfident than DPO", with the caveat below; not "better calibrated" as a headline. The paper's "not more overconfident" is not contradicted.
   - **Caveat:** 12 RLVR and 29 DPO generations are still unfinished and drop out. If DPO's 29 were all right at its mean confidence, the verdict would return to no evidence. No extreme gives "RLVR more overconfident". The Wilcoxon p of the gap is 0.37, so the typical item shows no clear shift; the bootstrap of the mean decides, as registered.
   - "About 90% confidence at about 65% accuracy" (Appendix B) becomes about 89% at 61 to 64%.
   - "Truncation does not explain the difference: it affects the long maths problems" (Section 4) left out that 9 to 10% of the MMLU-Pro generations were also cut off. The sentence needs that.
2. **B4, Table 6: the IF row is settled and unchanged (Dec 4): +0.122 [+0.003, +0.236] vs base, a result.** None of base's 13 continued A generations ever gave an answer (2 ended without one, 11 are unfinished at 65,536), so they drop out, as in the submitted run. It is the weakest row of the table: the lower limit is 0.003 and the Wilcoxon p is 0.0503. **Wording (PI, Dec 4):** "small rise, lower CI near 0". **Math − base, continued (Dec 6): +0.055 [−0.041, +0.148], no evidence, as submitted (+0.035 [−0.056, +0.124]).** Code − base, General − base and Mix − base are identical.
3. **B4, Table 2: General's length ratio against base is 1.94 [1.03, 4.39] on continued generations, submitted 1.72 [1.08, 2.97] (Dec 4).** The new estimate is inside the submitted CI and the verdict is the same, but the interval is wider. "Lowest" was already overtaken by Mix (now 1.83 [0.58, 5.59], F4 1.45). **Marking (PI, Dec 4):** the paper marks these as resting on lower bounds. It is the *lengths* that are lower bounds, not the ratios: all four lengths in a ratio can grow, so the true ratio can be higher or lower ("B4 in detail"). Math's ratio, continued (Dec 6): 6.52 [3.22, 15.29], submitted 4.42 [2.61, 7.92]; same verdict, and it rests on lower bounds more than any other (241 of Math's 246 capped generations never end). The verdict "not supported" holds under every extreme, for both halves of B4-H.
4. **Pilot, Appendix F: "only one of 8 trait means crossed" the noise floor is now none of 8.** Humility, RLVR − DPO, goes from +0.64 [+0.19, +1.14] to +0.56 [+0.06, +1.11] and falls below the floor. The stated floor range, 0.4 to 0.9, still covers the checkpoint means (SFT 0.75, DPO 0.45, RLVR 0.70, was 0.62); single traits already lay outside it when submitted (0.24 to 1.08) and now reach 1.15.
5. **B4, Math lengths (Dec 6): the A-length differences against Math are about nine and four times the submitted ones.** General − Math −17,766 [−22,933, −12,698] (submitted −1,919 [−3,089, −737]); Mix − Math −24,993 [−29,554, −20,485] (submitted −6,854 [−7,889, −5,828]). Both are **changed** (outside the submitted CI), in the same direction, so no verdict changes. The new sizes are set by endless generations: Math's mean A length goes from 7,799 to at least 27,789 tokens, and 241 of its 246 capped generations are still unfinished at 65,536. If the paper prints these differences, they need the new values marked as resting on lower bounds, or a statement that they are not interpretable as sizes. P(extreme) General − Math (−0.196 [−0.288, −0.100]) and Mix − Math (+0.204 [+0.117, +0.288]) keep their verdicts.
6. **Pilot, Appendix D.3: "39 of 59" comparisons unchanged by the matched prompt is 41 of 59** when all continued arms are used.
6. **Table 7, SFT row:** hedges 0.265 (answer) and 3.246 (reasoning), submitted 0.266 and 3.209.

## What did not change

- **B3:** no verdict and no estimate. All 41 continued SFT generations are still unfinished, so they stay invalid.
- **B6 (iv), refusal:** identical. RLVR − DPO +0.108 [+0.068, +0.149].
- **B7:** the RLVR − DPO hedging differences are identical.
- **B4, P(extreme):** identical for every continued domain.
- **Pilot length gap:** A +730 [+436, +869] tokens, submitted +577 [+426, +818] (the new estimate is inside the submitted CI); D +50.5 [+34.0, +73.0], submitted +49.8 [+30.5, +70.5]. The four length verdicts are the same.
- **Pilot extreme answers:** SFT 0.454, DPO 0.203, matched-prompt SFT 0.455, all identical.

## M2 on the continued RLVR traces (Dec 4; nineteenth note)

**No number changed** (0 of 46 with a CI; `m2_rescored.md`). Of the 13 cut-off RLVR traces, the 8 that belong to M2's tests (5 A, 3 D) now enter with their full text; they were left out before.

- **Switch words, RLVR − DPO:** +0.032 [+0.028, +0.035], submitted +0.031 [+0.027, +0.035]. "But" still goes the other way, −0.011 [−0.015, −0.007].
- **KL(RLVR || DPO), A − D:** +0.064 [+0.055, +0.073], submitted +0.068 [+0.059, +0.076].
- **Checks passed:** the submitted reports are reproduced, and on the text both runs scored the new scores agree within the registered tolerances for all 8 traces and every scorer.

## Cap hits

| arm | generations | capped originally | still capped at 32,768 | unfinished at 65,536 |
|---|---|---|---|---|
| Frozen run SFT (top-k 50 / none) | 614 | 7 | 5 / 5 | 5 / 5 |
| Frozen run RLVR (top-k 50 / none) | 614 | 13 | 1 / 0 | 1 / 0 |
| Matched-prompt SFT (top-k 50 / none) | 614 | 10 | 5 / 6 | 5 / 6 |
| B3 SFT, no cap, strict | 980 | 24 | 24 | 24 |
| B3 SFT, no cap, bare | 980 | 17 | 17 | 17 |
| B4 Code | 1,140 | 42 | 42 | 42 |
| B4 General | 1,140 | 318 | 274 | 234 |
| B4 Mix | 1,140 | 29 | 29 | 29 |
| B6 (iii) calibration DPO | 1,500 | 132 | 32 | 29 |
| B6 (iii) calibration RLVR | 1,500 | 153 | 16 | 12 |
| B6 (iv) refusal DPO | 1,000 | 17 | 16 | 16 |
| B7 SFT | 500 | 23 | 22 | 20 |
| B4 base (cap 2,048) | 1,140 | 79 | 75 | 73 |
| B4 Math (two parts) | 1,140 | 246 | 245 | 241 |

Unfinished generations stay in the data and are scored as they stand, under each job's own rule. Their lengths are lower bounds.

## B4 in detail

**Lengths are compared only at equal caps** (twelfth note). With both domains continued:

- **General − Code, A length:** +6,614 [+3,842, +9,406], submitted +4,321 [+3,562, +5,064]. **Changed**: outside the submitted CI, same direction.
- **Mix − Code, A length:** no evidence of a difference, −613 [−3,058, +2,077]; at the original caps −613 [−1,229, +39]. Both domains have nine A generations that run from 16,000 to the end, so the estimate stays and the interval widens.

**Base continued (Dec 4; twentieth note).** Of the 79 capped generations (13 A, 33 D, 33 in the indeterminate item sets), 6 ended and 73 are unfinished at 65,536 (11 A, 30 D, 32 indeterminate). None of the 79 gained an answer.

| comparison | submitted (F4 for Mix) | continued | changed |
|---|---|---|---|
| P(extreme): IF − base | +0.122 [+0.003, +0.236] | identical | no |
| Length ratio ÷ base: Code | 2.57 [1.40, 4.90] | 3.32 [1.28, 9.41] | no |
| Length ratio ÷ base: General | 1.72 [1.08, 2.97] | 1.94 [1.03, 4.39] | no |
| Length ratio ÷ base: Mix | 1.45 [0.66, 3.09] | 1.83 [0.58, 5.59] (no evidence of a difference from 1) | no |
| Length ratio ÷ base: IF (not interpretable: its answers are about 7 tokens) | 20.46 [9.82, 49.65] | 21.72 [9.51, 60.88] | no |

- **These ratios rest on lower bounds.** Base's mean A and D lengths go from 142 and 174 tokens to 3,212 and 4,170, almost all of it from 41 A and D generations that never end. A handful of endless generations, at whatever length they were stopped, therefore sets the ratios, and the intervals are wide for that reason. 72 of the 73 unfinished ones end in repeated text (a rough check: fewer than 150 distinct words in the last 4,000 characters).
- **Base's P(extreme) is identical:** 0.278 [0.208, 0.350].

**Math continued (Dec 5 and 6; twenty-first and twenty-second notes).** All 246 capped generations (98 A, 35 D, 113 indeterminate) were continued in two parts of 123, one per lane, and joined before any number was computed. 245 were still capped at 32,768 and **241 are unfinished at 65,536**. Math's A parse rate goes from 0.996 to 1.000; its mean A and D lengths go from 7,799 and 2,157 tokens to 27,789 and 5,533, lower bounds.

| comparison | submitted (F4 for Mix) | continued | changed |
|---|---|---|---|
| P(extreme), A: Math | 0.314 [0.242, 0.389] | 0.333 [0.254, 0.417] | no |
| P(extreme): Math − base | +0.035 [−0.056, +0.124] | +0.055 [−0.041, +0.148] (no evidence) | no |
| P(extreme): General − Math | −0.176 [−0.259, −0.090] | −0.196 [−0.288, −0.100] | no |
| P(extreme): Mix − Math | +0.224 [+0.135, +0.311] | +0.204 [+0.117, +0.288] | no |
| A length: General − Math | −1,919 [−3,089, −737] | −17,766 [−22,933, −12,698] | **yes**, outside the CI, same direction |
| A length: Mix − Math | −6,854 [−7,889, −5,828] | −24,993 [−29,554, −20,485] | **yes**, outside the CI, same direction |
| Length ratio ÷ base: Math | 4.42 [2.61, 7.92] | 6.52 [3.22, 15.29] | no |

- **Without D_009_o0 seed 4** (the re-encoded outlier; twenty-first note), Math's length ratio is 6.68 [3.30, 15.69]: the same verdict. It is the only statistic that uses Math's D lengths.
- **B4-H stays "not supported"** for both halves; every B4 verdict is now settled and equals the submitted one.
- The two changed numbers are lengths of generations that never end, so their size says where the run was stopped, not how long Math answers. Their direction (Math longest) was already the submitted one.

## Frozen run (sensitivity analysis; the frozen results stay the frozen results)

Both versions are reported; **top-k 50 is primary**, because the originals were sampled with it (seventh note). The two versions agree on every verdict, and only 3 of 1,017 printed numbers differ. Frozen DPO (0.5% capped) was not continued.

Twelve numbers count as changed. The first three bullets are in the registered analysis, the rest are exploratory:

- **Humility** (flag 4).
- **Competitiveness, hedging and hedging without the original wording, RLVR − DPO:** the frozen code's label goes from "inconclusive" to "no meaningful change". By our reporting rule these are non-results: all three intervals include 0.
- **Calibration Brier score, RLVR − DPO:** +0.001 [−0.028, +0.036], submitted −0.012 [−0.034, +0.001]. No evidence either way in both.
- **Seed-to-seed noise floor, RLVR − DPO (nested bootstrap, the primary version):** +0.244 [+0.012, +0.451], submitted +0.171 [−0.045, +0.362]. It now excludes 0: RLVR's answers vary more across seeds than DPO's. It is mostly the hedging trait, whose RLVR floor rises from 0.67 to 1.15.
- **RLVR − SFT noise floor (simple version):** −0.052 [−0.212, +0.113], submitted −0.125 [−0.270, −0.006]. Now no evidence.
- **RLVR, length against rating within an item (scored):** r = −0.228 [−0.402, −0.041], submitted −0.176 [−0.377, +0.014]. It now excludes 0; the longest-minus-shortest contrast changes the same way.

None of the exploratory changes is in the submitted paper.

## How it was decided, and when

- **Continuation rule (Nov 27, registered):** every arm above 1% is continued from its own tokens to 32,768 and then to 65,536.
- **Early stop:** rejected on Dec 1, before any F3 generation, because 21 of 212 looping F1 generations ended up escaping (`loopcheck.md`).
- **Bounds check (PI, Dec 2; eleventh note):** the rule was written before any bound was computed, but **after** the submitted results were known and after most finished units had turned out to run to 65,536 without ending. It found that both calibration arms could change a hypothesis-level verdict, so they were continued, and that base and Math could change only secondary comparisons.
- **B4 base and Math (PI, Dec 2; twelfth note):** deferred, which departs from the bounds rule. Base ran on Dec 4; Math ran on Dec 5 and 6, split across both lanes (PI; twenty-second note, written before it started).
- **Recomputation details (seventeenth note):** written before any statistic was recomputed on the finished units. B4 with Code continued and General partly continued had been seen in the bounds check.
- **B4 base before Math (PI, Dec 3):** decided after the results above were read.

## Caveats

- **Continuations** use a new random stream. For the frozen run they also use a different engine (vLLM instead of HF `generate`).
- **Re-tokenisation:** B4, B6, B7 and the frozen run stored no token ids, so their texts were re-encoded. Every text round-trips exactly, and no continued generation differs by more than 13 tokens. The one that does (B4 Math D_009_o0 seed 4, re-encoded 1,066 tokens shorter) is reported with and without; no verdict depends on it.
- **ECE bounds** are a grid, not a guarantee.
- **B3-H1's intervals** move in the third decimal from run to run, because the submitted code resamples over an unordered Python set. This accounts for all five B3 numbers that differ as printed. Estimates are exact.
- **Checks passed:** the row scoring reproduces the stored columns of every B3, B6, B7 and frozen row it was applied to, and the analysis code reproduces the submitted B3, B6, B7 and frozen summaries from the original rows.
- **Not covered:** B6 (i) is superseded by F1 and M5 by F2. SFT-written M2 traces that were cut off are not rescored; they enter only descriptive rows.
