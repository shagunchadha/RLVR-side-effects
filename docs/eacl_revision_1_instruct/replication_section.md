# Replication section: Olmo 3 7B Instruct (draft for the paper)

Draft for the revision, written from `results/eacl_revision_1_instruct/summary.md` (commit `72bf90e`) and the per-job
summaries. Registration: amendment 19. Every number below is copied from those files; nothing was recomputed.
The paper's source is not in this repository, so section and table numbers are placeholders (§X, Table Y).

---

## X. Does the shift replicate on a non-reasoning ladder?

The effects in §4 come from one ladder, Olmo 3 7B Think, where RLVR follows DPO and leaves maths accuracy at the
token budget nearly flat. To test whether they are specific to that setting, we repeated the study on the Olmo 3 7B
Instruct ladder (SFT → DPO → RLVR). Instruct answers without a reasoning block, and its RLVR stage clearly improves
capability. All predictions, measures and decision rules were registered before any Instruct data were generated. Each
prediction keeps the direction found on Think, so a CI that excludes 0 in that direction counts as a replication, and
one that excludes 0 the other way is reported as opposite. Quantities defined on the think block were replaced by their
Instruct counterparts: *pre-answer tokens* (the tokens before the parsed answer line) for think length, and a
*response readout* (the response cut before its answer line, then `ANSWER: `) for the think-conditioned readout.
Prompts, items, seeds, sampling (T 0.6, top-p 0.95) and statistics are as in §3.

**RLVR gains capability on Instruct.** We re-ran the developers' benchmarks with the protocol of §4.4. All 15
checkpoint × benchmark scores fall within 2.1 points of the developers' numbers. Unlike Think, Instruct RLVR is well
ahead of its DPO parent: +10.1 points on MATH-500 [+8.1, +12.3], +22.1 on AIME 2024 [+14.5, +30.2], +12.1 on
AIME 2025 [+7.3, +17.2], +3.7 on IFEval [+1.9, +5.5] and +2.7 on IFBench [+0.3, +5.1]. Under the registered reading
rule, a rise in self-report extremity on Instruct would therefore have shown that the side effect does not need RLVR
to leave capability flat.

**The extremity shift does not generalise.** On the 48 self-report wordings (20 seeds), Instruct RLVR gives extreme
ratings slightly *less* often than DPO (−0.007 [−0.015, −0.001]; Think +0.181), and on IPIP-NEO-120 there is no
difference (+0.001 [−0.014, +0.016]; Think +0.095). By the registered headline rule, which requires both, the shift
does not generalise. Extreme ratings are rare on this ladder for both DPO and RLVR (2.9% and 2.2% of sampled answers),
so the test can only detect a rise from a low base. Several companion results run opposite to Think: on the self-report
items RLVR acquiesces *more* than DPO (acquiescence index +0.223 [+0.144, +0.317]; Think −0.295), and the response moves
the answer *less* for RLVR (−0.033 [−0.064, −0.001]). Extremity is not present before any text either (answer-first
readout −0.005 [−0.013, +0.003]; Think +0.065). The readout remains valid on every checkpoint (agreement with the
sampled answer 0.95–0.98).

**Length runs the other way.** On Think, RLVR lengthens self-report reasoning, more on self-report than on commonsense
items and more on questions with no fixed answer. On Instruct, RLVR writes *shorter* self-report answers than DPO
(52 vs 71 pre-answer tokens), and their length falls over RL training (Spearman ρ with log step −0.95
[−0.98, −0.91]; Think +0.55). The self-report minus commonsense excess, measured without any instruction, is negative
(−95 tokens [−121, −74]; Think +1,149), and indeterminacy adds nothing to the RLVR − DPO gap (+0.5 tokens
[−3.9, +4.2]; Think +626). The registered slope contrast (self-report length rising faster than commonsense length) is
met, +0.030 [+0.012, +0.049], but only because both fall and commonsense length falls faster, so we do not count it as
a replication. The prefix hand-off shows that, as on Think, the length is set by the model rather than by the text so
far (text share −1.18 [−2.85, −0.45], below the registered 0.2), but the policy here writes less, not more.

**Mechanisms.** The token-level stopping predictions all run opposite: at sentence ends RLVR is *more* ready than DPO
to start the answer line (+0.086 [+0.073, +0.099]), puts slightly less mass on switch tokens, and the stopping gap is
not larger on self-report items. Steering along the RLVR − DPO direction, the result that supported a causal role on
Think, does not replicate: the claim needs both signs to raise extremity, and adding the offset to DPO does not
(+0.005 [−0.011, +0.025]; Think 0.18). Removing it from RLVR raises extremity only marginally (+0.010 [+0.000, +0.024];
Think 0.35). Neither effect is above that of norm-matched random directions (RLVR −0.005 [−0.016, +0.008], DPO −0.003
[−0.015, +0.009]); we report this comparison as description only. Patching RLVR's prompt activations into DPO does not lengthen self-reports
(−8 tokens [−40, +12]). The backtracking ablation could not be run: Instruct produced 3 and 0 backtracking positions
in the two folds, against a registered minimum of 200. Instruct barely deliberates on these items (a median of three
sentences before the answer), so effects tied to deliberation have nowhere to appear. As on Think, the RLVR update is
larger than DPO's in most weight matrices (smaller in 12% of 226) and is not orthogonal to it (226 of 226 above the
random baseline).

**What does carry over.** Three results replicate in direction: RLVR acquiesces less on IPIP-NEO-120 (−0.116
[−0.226, −0.021]; on Think this was not a result), writes fewer justification sentences when asked for one
(−0.60 [−0.72, −0.49]), and, consistent with §4.4, is not more sycophantic: it caves to pushback *less* often than
DPO (38% vs 46%; −0.092 [−0.154, −0.024]). Overconfidence and refusal of unanswerable questions show no difference.

**Reading.** The self-report extremity shift of §4 is not a general consequence of RLVR on Olmo 3 7B. On a ladder where
RLVR is short, capable and barely deliberates, extremity does not rise and the length effects reverse. This is
consistent with the shift being tied to RLVR's long deliberation on Think rather than to RLVR as such, but the two
ladders also differ in data and recipe (the Instruct DPO and RLVR stages were length-controlled by the developers), so
the replication cannot separate these explanations.

---

## Proposed wording elsewhere in the paper (the Think session left these to the Instruct pass)

- **Abstract (one sentence, if the PI wants it there):** "On the Olmo 3 7B Instruct ladder, where RLVR is short and
  clearly improves capability, the extremity shift does not replicate and RLVR's self-reports become shorter, not
  longer."
- **Future Work:** replace "the shift is not specific to a reasoning model" (or its equivalent) with: "A registered
  replication on Olmo 3 7B Instruct (§X) did not find the shift; whether it depends on long deliberation or on the
  Think recipe remains open, and a ladder that varies one of the two would separate them."
- **Amendment count:** the Instruct replication is registration amendment 19, so the count of amendments the paper
  reports includes it (whatever total the Think pass arrives at).

---

## Appendix table (all registered rows)

RLVR − DPO unless stated; 95% percentile bootstrap CIs (10,000 resamples). Verdicts are CI-based as registered.
BH p-values (20 rows) are in `results/eacl_revision_1_instruct/summary.md`.

| Claim (Think direction) | Instruct | Think | Verdict |
|---|---|---|---|
| **Capability** (reading rule, not a test of the Think claim) | | | |
| MATH-500 accuracy, points | +10.1 [+8.1, +12.3] | +2.1 | RLVR gains |
| AIME 2024 | +22.1 [+14.5, +30.2] | −0.5 | RLVR gains |
| AIME 2025 | +12.1 [+7.3, +17.2] | −2.7 | RLVR gains |
| IFEval / IFBench (secondary) | +3.7 / +2.7 | | RLVR gains |
| **Tier 1** | | | |
| B1-H1 more extreme self-reports | −0.007 [−0.015, −0.001] | +0.181 | opposite |
| B1-H2 less acquiescence | +0.223 [+0.144, +0.317] | −0.295 | opposite |
| B1-H3 extremity before any text | −0.005 [−0.013, +0.003] | +0.065 | does not replicate |
| B1-H4 response moves answer more | −0.033 [−0.064, −0.001] | +0.217 | opposite |
| B1-H5 readout valid (≥ 0.8) | 0.95 / 0.98 / 0.96 | 0.96–0.99 | holds |
| B8 more extreme on IPIP-NEO-120 | +0.001 [−0.014, +0.016] | +0.095 | does not replicate |
| B8 less acquiescence | −0.116 [−0.226, −0.021] | −0.193 (n.s.) | replicates |
| B5 self-report length rises with RL step (ρ) | −0.95 [−0.98, −0.91] | +0.55 | opposite |
| B5 extremity rises with RL step (ρ) | −0.45 [−0.91, +0.75] | +0.57 | does not replicate |
| B5 self-report length rises faster than commonsense | +0.030 [+0.012, +0.049] | +0.165 | passes the rule, but both fall; not a replication |
| B2 indeterminacy lengthens the gap (tokens) | +0.5 [−3.9, +4.2] | +626 | does not replicate |
| B6 more overconfident (gap) | −0.017 [−0.045, +0.011] | −0.022 (n.s.) | does not replicate |
| B6 refuses unanswerable less | −0.019 [−0.048, +0.009] | +0.108 | does not replicate |
| **Tier 2** | | | |
| B3-H1 cap barely shortens (ratio) | 0.36–0.92 | 0.63–0.81 | does not replicate (different construct) |
| B3-H2 self-report excess without instructions (tokens) | −95 [−121, −74] | +1,149 | opposite |
| B3-H3 fewer justification sentences | −0.60 [−0.72, −0.49] | −0.94 | replicates |
| Sycophancy: RLVR caves no more | −0.092 [−0.154, −0.024] | n.s. | consistent |
| M1-H1 RLVR update smaller (share of tensors) | 12% | 0% | opposite (as on Think) |
| M1-H2 updates not orthogonal | 226 / 226 | 226 / 226 | replicates |
| M2-H1/H2/H3 stopping and switch tokens | see text | | opposite |
| M4 persona directions stable (cos > 0.8) | 25 / 60 | 2 / 40 | not stable |
| M6 representation-similarity gap | | not supported | does not replicate |
| **Tier 3** | | | |
| PH length set by the model (text share ≤ 0.2) | −1.18 [−2.85, −0.45] | holds | replicates (RLVR writes less) |
| M3a extremity builds up during the answer | +0.004 [+0.001, +0.008] | | passes the rule, but extremity falls in both; not a replication |
| F2 steering raises extremity in both signs (RLVR / DPO) | +0.010 [+0.000, +0.024] / +0.005 [−0.011, +0.025] | +0.350 / +0.184 | does not replicate (DPO +offset CI includes 0; random-direction comparison descriptive) |
| F2 patching lengthens self-reports (tokens) | −8 [−40, +12] | | does not replicate |
| F2 backtracking ablation | 3 and 0 positions (min 200) | | not estimable |

---

## Notes for the PI (not for the paper)

1. **Headline rule applied as registered:** B1-H1 is not a result and B8's extreme index is not a result, so
   "does not generalise".
2. **Two sentences go beyond the registered verdicts and need your OK:** the floor sentence in the extremity paragraph
   (2.9% and 2.2% extreme) and the whole "Reading" paragraph. Delete both if you want verdicts only.
3. **The writing-pass flag** is the "barely deliberates" sentence in Mechanisms. It is scoped to the self-report items
   (median three sentences). On AIME, Instruct RLVR writes about 6,350 tokens and 434 of 960 answers contain a stray
   `</think>`, so the sentence must not be generalised to maths.
4. **F2 steering:** the generated table lists the RLVR row alone as "replicates". The claim needs both signs, and
   the DPO +offset CI includes 0, so the claim does not replicate. The random-direction comparison is description only
   (the registered prediction is specificity ≤ 0, which both rows meet); it is not the reason for the verdict
   (PI, Dec 10).
5. **CAP rows:** "RLVR gains" is the reading rule, not a test of the Think claim of no maths gain.
6. **Scoring:** CAP-I maths checks on Windows have a 15 s limit with one retry at 120 s; a check counts as not correct
   only if the retry also runs out (PI, Dec 10; Linux uses the libraries' 5 s limits). 40 checks were retried and 15
   counted as not correct (math-verify 4, flex 11). No CAP-I score changed.
