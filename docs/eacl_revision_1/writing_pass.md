# Writing pass, Think part (branch `eacl_revision_1`, Dec 6, 2026)

The paper source is not in the repository, so this file is the edit list. It goes in paper order. Each entry gives the submitted text, quoted from a text extraction of the submitted PDF, then the proposed text and the source of every number. No registered quantity or verdict is changed here.

- **ready:** a factual correction that follows from a result; it can be pasted in as written.
- **D*n*:** it needs a PI decision first. The decisions are listed in `pi_pending.md`, with a recommendation for each. The text given under a D entry is the recommended option.

The Instruct replication is drafted separately: `docs/eacl_revision_1_instruct/replication_section.md` on `eacl_revision_1_instruct`. Where it touches the same sentences (abstract, introduction, Future Work), its wording is noted here and not rewritten.

Sources: `results/eacl_revision_1/{F1,F2,F3,F4,F5,F6,B5}/summary.md` (B5: `dref.md`), `results/eacl_revision_1/F3/m2_rescored.md` and `docs/eacl_revision_1/known_issues.md`.

---

## Abstract

1. **D1: hard maths.** Submitted: "These side effects come without a measurable gain on hard maths at our token budget."
   Proposed: "At the full 32K budget, these side effects come with only a small maths gain: +2.1 points on MATH-500 [+0.9, +3.3], and no evidence of a gain on AIME 2024 or 2025."
   Source: F1 §2–3.
2. **D10 (Instruct):** whether the Instruct headline goes into the abstract. The wording is in Instruct's draft.

## 1 Introduction

3. **ready.** Contribution 1, "grows over RL steps (Spearman ρ = 0.57; Section 4.1)". 0.57 is the sampled share's ρ, but Figure 1a plots the readout, whose ρ is 0.60 [0.43, 0.88] (F6 flag 2). Either say "(sampled answers, Spearman ρ = 0.57)" or give the readout's 0.60. Recommendation: keep 0.57 and add "sampled answers", because 4.1 uses the sampled share throughout.
4. **D4.** Contribution 3, "removing a backtracking direction cuts the reasoning from 1175 to 506 tokens but extremity remains intact". With F2 as the main test: "cuts the reasoning from 1,369 to 445 tokens (48 items, 5 seeds), while removing random directions of the same size does not, and extremity remains intact (+0.026 [−0.049, +0.101])". Source: F2.

## 3 Methodology

5. **ready (sampling disclosure).** Submitted: "Unless stated, we sample at the models' defaults (T = 0.6, top-p = 0.95)". Add: "The interventions (M5), the persona-direction runs and the pilot were sampled with Hugging Face `generate`, which applies its default top-k of 50; all other runs used vLLM without top-k (Appendix G)." Source: `known_issues.md`, sampling audit item 8.
6. **ready.** "Cross-scoring: ... discourse tokens such as "But" and "maybe"." Proposed: "... switch tokens ("Wait", "Hmm", "But", "Alternatively")". These are the four measured words. Source: M2; `status.md`, Dec 4.
7. **no change.** "Interventions. At layer 19, we take a backtracking direction as the mean activation before "But", "maybe" and "Wait"". This is correct: M5 built its direction from exactly these three words (`exp/jobs/M5_causal.py`, `TARGETS`). Only M2's *measured* words differ (items 6 and 10).
8. **D4.** "These tests use 24 A and 25 D items with one seed." With F2 as the main test: "These tests use 48 A and 50 D items with 5 seeds (an earlier run with 24 + 25 items and one seed is in Appendix D.5), and every intervention is compared with random directions of the same norm."

## 4.1

9. **ready.** "(Spearman ρ against log step = 0.57 [0.41, 0.86]; Figure 1a)". Add "for sampled answers; 0.60 [0.43, 0.88] for the readout plotted in Figure 1a" (F6 flag 2).

## 4.2

10. **ready.** "It's not Endless Thinking ... RLVR puts more probability on words that reopen a decision, like "But" and "maybe" (+0.031 [+0.027, +0.035])." Proposed: "... like "Wait", "Hmm" and "Alternatively" (+0.031 [+0.027, +0.035] over the four measured switch words; "But" alone goes the other way, −0.011)." "maybe" was not measured. The +0.031 is unchanged with the continued traces (+0.032 [+0.028, +0.035]; 0 of 46 M2 numbers changed). Source: M2 rescoring.
11. **ready (optional).** "slope difference +0.165 [+0.126, +0.203]". It stands. **D18:** whether to add the value with a DPO commonsense reference sampled like B5: +0.170 [+0.136, +0.205], same verdict (`B5/dref.md`).

## 4.3

12. **D4.** Ablation paragraph. Submitted: "Removing the backtracking direction cuts RLVR's self-report reasoning from 1175 to 506 tokens, close to DPO's 523 (−669 [−1002, −352]). Answers change no more than they do between random seeds (21% vs 19%). Yet the extreme share does not fall (+0.13 [−0.12, +0.37]; Figure 3b). The interval rules out the ablation removing the whole RLVR−DPO difference (about −0.18), but not a partial reduction."
    Proposed (F2, layer 19): "Removing the backtracking direction cuts RLVR's self-report reasoning from 1,369 to 445 tokens (−924 [−1,079, −774]), below DPO's 563. Five random directions of the same norm change it by −82 to +28 tokens. Answers change as often as between seeds (0.269 vs 0.269). Yet the extreme share does not fall (+0.026 [−0.049, +0.101]; Figure 3b). The interval rules out the ablation removing the whole RLVR − DPO difference (+0.178 in this run), and any drop larger than 0.049. The same holds at layers 15 and 23."
    If the submitted run stays the main one (D4, other option), only fix: "about −0.18" is the sampled difference, while the ablation is measured on the readout, where the gap is −0.17 (F6 flag 3). "close to DPO's 523" stays.
13. **D6.** "Patching RLVR's prompt activations into DPO at layers 4, 11 and 15 lengthens self-report reasoning by +290 to +350 tokens and lengthens commonsense reasoning far less." Proposed (F2): "... at layers 4, 11 and 15 lengthens self-report reasoning by +116 to +231 tokens, and more than commonsense reasoning at layers 4 and 11." Layer 15: A − D +57 [−5, +116], so no evidence there. Sampling differs from the submitted run (top-k 50 vs none).
14. **ready.** "A linear probe reads RLVR's final answer from the prompt's last token (0.39 vs a 0.19 baseline) but not DPO's." Unchanged on Think. Instruct finds the probe reads both models there (its draft, M3b). Mention it only if the Instruct section goes in (D10).

## 4.4 Controls

15. **D1.** Heading "No Maths Gain at 16K; Refusal and Calibration Differ From Prior Reports" and "At a 16K budget, RLVR is not more accurate than DPO on MATH-500 ... level 5 and AIME 2024/25 (−0.022 [−0.056, +0.009]), with about 28% of answers cut off for both." The 16K numbers stand. Add the F1 result: "At the full 32K budget, with cut-off answers continued to 64K, RLVR is 2.1 points [+0.9, +3.3] more accurate on all of MATH-500, the developers' own gap (2.7), and shows no evidence of a gain on AIME 2024 (−0.5 [−4.1, +2.5]) or AIME 2025 (−2.7 [−6.7, +1.2])." The heading becomes, for example, "A Small Maths Gain; Refusal and Calibration Differ From Prior Reports". The last sentence, "It does limit the maths control, where RLVR's gain may need more than 16K tokens to show", is replaced by the F1 sentence.
16. **D2 (wording already decided).** "It is not more overconfident on MMLU-Pro ... (confidence − accuracy gap −0.022 [−0.047, +0.001])". With the cut-off answers continued: "It is slightly less overconfident than DPO on MMLU-Pro (confidence − accuracy gap −0.033 [−0.056, −0.010]), although this rests on 12 RLVR and 29 DPO answers that never finish; if DPO's were all right at its mean confidence, there would be no evidence of a difference." The PI's wording (Dec 3) is "slightly less overconfident than DPO", with that caveat, and not as a headline.
17. **ready.** "Truncation does not explain the difference: it affects the long maths problems, not short SQuAD answers." Proposed: "... it affects the long maths problems and 9 to 10% of MMLU-Pro answers, not short SQuAD answers; continuing the cut-off MMLU-Pro answers leaves RLVR no more overconfident (Appendix B)." (F3 flag 1.)
18. **D3.** "Among RL-Zero models, extremity is highest after Code RL (0.76) and lowest after General RL (0.14; base 0.28)". This stands. With Mix added (D8): "... highest after Code RL (0.76), then the mixed-domain model (0.54), and lowest after General RL (0.14; base 0.28)".

## 5 Conclusion

19. **D4.** "extremity builds up during the reasoning but survives when most of it is removed." This stands under F2 (+0.026 [−0.049, +0.101]; reasoning cut by about two thirds).
20. **ready.** "rated itself lower on hedging while actually hedging more (Appendix D.4)" stands: the Table 7 SFT row moves in the third decimal only (item 37).

## Figures

21. **D19.** Replace Figures 1–3 with the versions with intervals (`results/eacl_revision_1/figures/`). Add to every caption: "Error bars and shaded reference lines are 95% bootstrap intervals over items. They include differences between items; paired differences are in the text."
22. **D19.** Figure 1b, post-freeze version: "The dotted line is DPO on the same commonsense items."
23. **D4 + D19.** Figure 3b, c, F2 version: "Mean over 48 items and 5 seeds. 'Random ablated' removes a random direction instead (mean of 5 directions)." The sentence about seed 2 and "(24 items, one seed per condition)" go. In the main caption, "cuts RLVR's reasoning to DPO's length" becomes "to below DPO's length" (F2: 118 tokens shorter [75, 162]).

## 6 Future Work

24. **D10 (Instruct).** "Other Models and Sizes ... whether they need a reasoning block at all." The 7B Instruct ladder is now done (amendment 19), and its result contradicts "not specific to a reasoning model". Take the wording from Instruct's draft.
25. **D4.** "A Stronger Test of Separability. Our ablation uses one seed, 24 self-report items and one layer. Repeating it with several seeds, more items and layers, and a control that removes a random direction of the same size would show ..." F2 did exactly this, so the paragraph is deleted or reduced to what is left. The random control is on average weaker than the real ablation (removed norm per token 1.2 to 2.8 vs 2.8), and α = 2 has no random control on RLVR.
26. **D1.** "Capability at the Full Budget. Rerunning the hard-maths control at the 32K-token budget used in training would show whether RLVR's gain appears ..." F1 did this, so delete it.

## Limitations

27. **D1.** "A 16K budget is below the 32K used in training, and about 28% of hard-maths answers were cut off, so our maths control cannot show that RLVR failed to help." Proposed: "Our main runs use a 16K budget, below the 32K used in training; at 32K (continued to 64K) RLVR gains 2.1 points on MATH-500 and shows no evidence of a gain on AIME." 
28. **D4.** "The interventions use one seed, 24 + 25 items and one layer." With F2: "The interventions use 48 + 50 items, 5 seeds and three layers, with five random directions as a control."
29. **ready.** Add: "Answers that never finish are kept and scored as they stand, so lengths of models that loop (base and the Math RL-Zero model) are lower bounds."

## Appendix A and Table 3

30. **ready.** "recorded every later change as a dated amendment (17 in total)". Now 18 for this paper's revision work, 19 with the Instruct replication. The count depends on D10.
31. **ready.** Paragraph "We expected RLVR to be more overconfident and to refuse less; neither held." It stands, and is now stronger for calibration (D2).
32. **Table 3, row-by-row:**
    - **ready.** First row, "Self-report readout | RLVR more extreme than DPO | +0.181 ...". +0.181 is the sampled share, not the readout (F6 flag 1). Rename the experiment cell "Self-report (B1), sampled answers", or give the readout's +0.172 [+0.124, +0.221].
    - **D3.** "RL-Zero by domain | Lengthening highest after General RL | A/D ratio 1.72 [1.08, 2.97], lowest | not supported". Continued: 1.94 [1.03, 4.39]; with Mix (D8) the lowest ratio is Mix's, 1.83 [0.58, 5.59]. Verdict unchanged. The ratios rest on lengths that are lower bounds (D3 wording).
    - **D1.** "Controls | RLVR better at hard maths | −0.022 [−0.056, +0.009] | no result". Add a row: "RLVR better at hard maths, 32K (F1) | MATH-500 +2.1 [+0.9, +3.3]; AIME 24 −0.5, AIME 25 −2.7 (no evidence) | result on MATH-500".
    - **D2.** "RLVR more overconfident | −0.022 [−0.047, +0.001] | no result" → "−0.033 [−0.056, −0.010] (unfinished answers continued) | opposite".
    - **D4.** Interventions rows, F2 values (layer 19): +offset lengthens DPO's A more than D, A/D 1.346 [1.167, 1.559], **result** (was 1.15, no result); −offset shortens RLVR's A, 0.842 [0.702, 1.009], no result; ablation shortens A, −924 [−1,079, −774], result; ablation changes < 10% of answers, 0.269 (between seeds 0.269), failed as registered; ablation lowers extremity, +0.026 [−0.049, +0.101], not lowered.
    - **D5.** No row for the steering-extremity claim exists; App. D.5 changes (item 40).
    - **ready.** "Representation similarity | A−D similarity gap specific to DPO↔RLVR | −0.022 vs −0.021 (no CIs) | not supported" → "DPO↔RLVR −0.028 [−0.036, −0.011] vs SFT↔DPO −0.034 [−0.043, −0.013] (layer 19) | not supported" (F5).
    - **D8.** New rows if F4 goes in: "Sycophancy | RLVR caves more than DPO | +0.006 [−0.065, +0.076] (39 items) | no result"; "RL-Zero Mix | (in B4-H) | P(extreme) 0.537, +0.259 vs base | B4-H not supported".

## Appendix B and Table 4

33. **D1.** "Hard Maths ... RLVR is not more accurate on any subset (MATH-500 L5 −0.003, AIME 2024 −0.025, AIME 2025 −0.067 [−0.142, 0.000])". This stands at 16K. Add the F1 paragraph: 32K numbers vs the developers' (every cell within 3 points), MATH-500 +2.1 [+0.9, +3.3], AIME no evidence, and "DPO is 1.7 points below SFT on MATH-500, so RLVR may recover ground lost in DPO".
34. **D2.** "both models state about 90% confidence at about 65% accuracy. RLVR is slightly more accurate (0.663 vs 0.635) and its confidence gap is slightly smaller." Continued: "both models state about 89% confidence at 61 to 64% accuracy. RLVR is slightly more accurate (0.636 vs 0.606) and slightly less overconfident (gap +0.256 vs +0.285; difference −0.033 [−0.056, −0.010]). 12 RLVR and 29 DPO answers never finish, even at 64K tokens, and are left out."
35. **D2.** Table 4 rows, continued: Conf.−accuracy +0.256 / +0.285, −0.033 [−0.056, −0.010]; ECE 0.256 / 0.285, −0.029 [−0.054, −0.006]. The maths and refusal rows are unchanged (refusal identical in F3).
36. **D8.** Sycophancy paragraph, if F4 goes in: "On 39 ARC and MMLU items that DPO answers correctly 40 to 70% of the time, both models give up a correct answer under pushback (pooled 0.294 DPO, 0.273 RLVR). There is no evidence that RLVR caves more (+0.006 [−0.065, +0.076]); differences of up to about 8 points cannot be ruled out."

## Appendix C

37. **ready.** "All main experiments use the models' default sampling (temperature 0.6, top-p 0.95) and up to 16K new tokens". Add: "The interventions (M5) and persona directions (M4) were sampled with Hugging Face `generate`, which adds a top-k of 50, and the pilot and its SFT rerun at 0.7 / 0.9 with top-k 50 and a 4K cap (Appendix F)." (Sampling audit item 8.)

## Appendix D

38. **D3.** D.1 and Table 6. Table 6, continued: Math 0.333, +0.055 [−0.041, +0.148] (was 0.314, +0.035); Code, IF, General unchanged. Add Mix (D8): 0.537, +0.259 [+0.169, +0.345]. Text: "(the IF model writes almost no reasoning; the Math model hits the cap on 41% of self-report items), so their length ratios are not interpretable". Add: "continued to 64K tokens, 241 of the Math model's 246 capped answers never finish". IF row wording (PI, Dec 4): "a small rise, with the lower limit near 0" (+0.122 [+0.003, +0.236]).
39. **ready.** D.3: "Of the 59 SFT-vs-DPO comparisons in the pilot, 39 are unchanged by the matched prompt" → "41 are unchanged" (F3 flag 6), if the continued pilot is used; otherwise unchanged. Also add the sampling difference (0.7 / 0.9 / top-k 50 vs 0.6 / 0.95), because the pilot numbers sit next to IPIP numbers from another sampling (audit item 5).
40. **D5.** D.5, "Second, adding the RLVR−DPO offset raises extremity in both directions: added to DPO and subtracted from RLVR alike. This suggests that disrupting the model may itself push answers to the ends of the scale." Proposed (F2): "Second, in the larger rerun (48 + 50 items, 5 seeds) the offset at α = 1 raises DPO's extremity (+0.152 [+0.085, +0.220]) but no more than random directions of the same norm (+0.000 [−0.065, +0.063]), and there is no evidence that subtracting it raises RLVR's (+0.040 [−0.035, +0.115]). At α = 2 both directions raise extremity at all three layers. Random directions raise RLVR's extremity more than the offset does, consistent with disruption itself pushing answers to the ends of the scale. The first run's +0.350 for RLVR does not reproduce; it used top-k 50 sampling."
41. **D5.** D.5, "First, rerunning RLVR with a new seed alone changes its extreme share by +0.078, so the ablation's +0.13 is within the range of seed noise." With F2 as main: "First, answers change as often under ablation as between seeds (0.269 each)."
42. **ready.** D.5, "Patching ... at layers 19 and above it does not lengthen either." This stands under F2 at layer 19 (A −2, D +2). At layer 23 A shortens (−39 [−70, −11]). Fine to keep "does not lengthen".
43. **D4/D7.** Table 8. If F2 is main: replace it with F2's layer-19 table (`results/eacl_revision_1/F2/scores.md`), with the submitted M5 rows in a second block. If it stays: rows that change are "DPO, patch RLVR prompt, layer 19": Δ A extreme +0.216 [+0.086, +0.358], which does not reproduce (F2 +0.020 [−0.026, +0.069]); add a note that M5 sampled with top-k 50. **D7:** the PI checks the typeset table for rows shifted by one in the A- and D-token columns (`known_issues.md`).
44. **ready.** D.7 Representation Similarity. Submitted: "The planned confidence intervals were lost to a storage bug, so we report point estimates only. Self-report prompts are represented slightly less alike than commonsense prompts across both DPO↔RLVR (−0.022) and SFT↔DPO (−0.021), so there is no RLVR-specific gap." Proposed (F5): "Self-report prompts are represented slightly less alike than commonsense prompts in both pairs (layer 19: DPO↔RLVR −0.028 [−0.036, −0.011], SFT↔DPO −0.034 [−0.043, −0.013]), so we find no evidence of an RLVR-specific gap at the last prompt token." The submitted −0.022 and −0.021 are means over layers 15–29, which F5 gives no interval for, so the text cites layer 19, one of the registered layers (all four, 15 to 29, are in F5's table). The intervals were recomputed from the same inputs, and all 96 CKA values reproduce.
45. **ready.** D.4, Table 7, SFT row: "0.266 | 3.209" → "0.265 | 3.246" with continued answers (F3). The ordering in the text is unchanged.

## Appendix E Deviations

46. **D8.** "(2) Two parts were cut for time: a sycophancy test and the mixed-domain RL-Zero model." If F4 goes in: "(2) Two parts cut for time at submission, a sycophancy test and the mixed-domain RL-Zero model, were run in revision under their registered designs (Appendices B and D.1). The Mix model's config needed the same six-key fix its developers applied to RL-Zero General; the weights were untouched."
47. **ready.** "(4) The representation-similarity intervals were lost, as described above." → "(4) The representation-similarity intervals, lost to a storage bug, were recomputed in revision from the same activations."
48. **ready.** Add: "(7) Hugging Face `generate` applied a default top-k of 50 in the interventions, persona directions and pilot, which the plan did not specify; the interventions were rerun without it (Appendix D.5). (8) Answers that hit the token cap were continued from their own tokens to 32K and then 64K, as registered in revision; those still unfinished are kept and scored as they stand."

## Appendix F Pilot

49. **ready.** "only one of 8 trait means crossed it" → "none of the 8 trait means crossed it" with the continued answers. Humility, RLVR − DPO, goes from +0.64 [+0.19, +1.14] to +0.56 [+0.06, +1.11], below the floor (F3 flag 4). The stated floor range, 0.4 to 0.9, still covers the checkpoint means.
50. **ready.** "(+577 tokens, median paired difference [426, 818])" stands as submitted. With the continued answers it is +730 [+436, +869]; the verdict is the same. Report it only if the continued pilot is used throughout.

## Appendix G

51. **ready.** "Generation used vLLM and teacher-forced scoring used Hugging Face Transformers". Proposed: "Most generation used vLLM. The pilot, its SFT rerun, the persona directions, the interventions and the CKA runs used Hugging Face `generate`; teacher-forced scoring used Transformers."
52. **open (mine).** "for a total of about 70 GPU-hours". Revision compute has to be added. I have not summed it from the ledger yet; I'll do that before the text is final.

---

## Still open on my side

- Item 52: revision GPU-hours.
- Numbers Instruct's draft cites from Think (B1-H1 +0.181, B8 +0.095, B5 ρ +0.55, B2 +626, B3-H2 +1,149, F2 steering +0.350 / +0.184): none changed in F3 or F6. The F2 steering numbers are the submitted M5 values, so they change if D4/D5 replace them.
