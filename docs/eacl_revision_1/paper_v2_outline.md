# paper_v2: section-by-section outline (for the PI's approval; no prose yet)

Target: EACL 2027 Student Research Workshop, long paper. 8 pages of main text; Limitations comes after the Conclusion and does not count; references and appendix are unlimited. ACL style, `[review]` mode, anonymous.

Sources: the submitted paper (Nov 7), `docs/eacl_revision_1/writing_pass.md` (items in brackets, e.g. [W12]), the Think results summaries (`results/eacl_revision_1/*/summary.md`) and the Instruct replication (`results/eacl_revision_1_instruct/summary.md`, `docs/eacl_revision_1_instruct/replication_section.md` on `eacl_revision_1_instruct`).

**Instruct numbers are provisional** until the Instruct session commits its current fixes (bounds may move by up to 0.001). Every Instruct number in the draft carries a `\prov{}` marker until then.

**Open decisions this outline assumes** (my recommendations from `pi_pending.md`; each is marked in the outline as *[assumes Dn]*, so a different choice changes only that part):

| decision | assumed here |
|---|---|
| D1 hard maths | full-budget result in the main text; abstract says "only a small maths gain at the full budget" |
| D2 calibration numbers | continued numbers, with the caveat |
| D3 RL-from-base values | continued values; lengths marked as lower bounds |
| D4 main intervention test | the larger rerun is the main test; the submitted run goes to the appendix |
| D5 steering sentence | rewritten, not deleted |
| D6 patching sentence | rerun numbers, "at layers 4 and 11" |
| D8 cut parts | mixed-domain RL-from-base model and sycophancy test both added |
| D18 matched commonsense reference | +0.165 in the text, matched value in the appendix |
| D19 figures | interval versions replace the submitted figures |
| D10 Instruct | its own section in the main text, one sentence in the abstract |

## Title

Keep "Beyond the Reward: A Checkpoint-Level Study of Off-Domain Side Effects of RLVR in Olmo 3". *Option for you:* add a subtitle hinting at the two ladders. I would not change it without your OK.

## Abstract (~200 words)

Five points, one or two sentences each:
1. What RLVR is; why Olmo 3's released checkpoints let us test its side effects stage by stage.
2. On the reasoning model, RLVR makes self-reports more extreme (40% vs 22% extreme answers) and this grows over RL training.
3. It thinks longer on questions with no fixed answer; swapping models mid-reasoning shows the model, not the text so far, sets the length.
4. Extremity builds up during reasoning, but removing a backtracking direction shortens reasoning without removing extremity, and this holds against random directions in a larger rerun. *[assumes D4]*
5. Only a small maths gain at the full token budget. *[assumes D1]* On the non-reasoning Instruct ladder, where RLVR clearly improves capability, the extremity shift does not appear and self-reports get shorter. *[assumes D10]*

## 1 Introduction (~0.9 page)

- Para 1: RLVR's known effects on its own tasks, and the open question of side effects elsewhere (reused, simplified).
- Para 2: why checkpoints matter: same model before and after each stage, plus steps inside the RL run.
- Para 3: what we found, as 4 contributions. Update contribution 1 (ρ wording, [W3]), contribution 3 (rerun numbers [W4], *assumes D4*). Add contribution 4: the Instruct replication and what it rules out.
- Para 4: design commitment: every hypothesis registered before the data; one sentence on the post-submission revision (re-runs at the full budget, larger intervention test, second ladder), all registered first.

## 2 Related work (~0.5 page)

Reused, shortened by about a third to make room. Add one sentence on length-controlled RL recipes (relevant to the Instruct reading). No new claims.

## 3 Method (~1.0 page)

- **Models.** The Think ladder (SFT → DPO → RLVR, 8 checkpoints from inside the RL run), the RL-from-base models (Math, Code, instruction following, General, and the mixed-domain model *[assumes D8]*), and the Instruct ladder.
- **Questions.** Self-report items, commonsense items, the determinacy grid, the personality questionnaire (Table 1 kept, one row added for the Instruct reuse).
- **Measures, defined once in plain words:** extreme share; reasoning length; the readout (the probability of each rating right after reasoning ends); confidence interval.
- **Sampling and budgets.** Default sampling (0.6 / 0.95), 16K tokens for the main runs; answers that hit the limit are continued to 32K and then 64K, and answers that never finish are kept and scored as they stand. One sentence disclosing the top-k 50 used by the Hugging Face runs [W5, W37].
- **Instruct counterparts.** Tokens before the answer line instead of reasoning length; a response readout instead of the reasoning readout.
- **Statistics.** Paired bootstrap over items, 10,000 resamples; how we word a non-result.

## 4 Results on the reasoning model (~3.2 pages)

Each subsection opens with its finding.

- **4.1 RLVR makes self-reports more extreme.** +0.181, the questionnaire replication, growth over RL steps (ρ for sampled answers and for the plotted readout [W9]). Figure 1 (interval version, with the DPO commonsense line [W21, W22], *assumes D19*).
- **4.2 RLVR thinks longer on questions with no fixed answer.** Determinacy grid (Table 2), the prefix swap (Figure 2 with intervals), the switch-word result with the correct example words "Wait", "Hmm", "Alternatively" [W10]; slope difference +0.165 [W11, *assumes D18*].
- **4.3 Extremity builds up during reasoning, but the two can be separated.** Trajectory (Figure 3a). Ablation from the rerun: reasoning shortened by about 900 tokens, specific against random directions; no evidence that extremity falls (+0.026 [−0.049, +0.101]) [W12, *assumes D4*]. Patching sentence with rerun sizes, "at layers 4 and 11" [W13, *assumes D6*]. Probe sentence unchanged [W14]. Figure 3b, c from the rerun [W23].
- **4.4 Capability and controls.** New heading. Full-budget maths: +2.1 [+0.9, +3.3] points on MATH-500, no evidence on AIME 2024/2025 (with the bounds the tests can't rule out); the 16K result kept beside it [W15, *assumes D1*]. Instruction following. Calibration: "slightly less overconfident than DPO", with its caveat [W16, *assumes D2*]. Refusal. Sycophancy: no evidence that RLVR caves more [*assumes D8*]. RL-from-base: extremity depends on the reward domain, highest after Code, and the mixed-domain model [W18, *assumes D3, D8*].

## 5 Does it replicate on a non-reasoning model? (~1.2 pages, new) *[assumes D10]*

Built from the Instruct draft, rewritten in the paper's plain style. All numbers provisional until the Instruct fixes land.
- Para 1: why Instruct is a useful test (no reasoning block; RLVR clearly gains capability: +10.1 MATH-500, +22.1 AIME 2024).
- Para 2: the extremity shift does not appear (−0.007 [−0.015, −0.001]; questionnaire +0.001 [−0.014, +0.016]); extreme answers are rare on this ladder, so only a rise from a low base was detectable.
- Para 3: length runs the other way (shorter self-reports, falling over RL training; no extra length for open questions).
- Para 4: what carries over (less acquiescence on the questionnaire, fewer justification sentences, no more sycophancy) and what can't be tested (too little backtracking to ablate).
- Para 5: reading: consistent with the shift being tied to long deliberation, but the ladders also differ in data and recipe, so this cannot separate the two.
- Optional Figure 4: a small side-by-side plot of Think vs Instruct effects for the registered headline measures. *Your call: it costs about a third of a page.*

## 6 Conclusion and future work (~0.6 page)

Merge the submitted Conclusion and Future Work to save space.
- Restate the findings in 4 sentences, with the Instruct result.
- Future work: rewrite "not specific to a reasoning model" in line with the replication [W24]; delete the "stronger test" paragraph, which is now done [W25, *assumes D4*]; delete "capability at the full budget", which is now done [W26, *assumes D1*]; keep other models and sizes, with a ladder that varies deliberation and recipe one at a time.

## Limitations (after the conclusion; does not count)

Update the maths budget sentence [W27], the intervention sentence [W28], answers that never finish [W29], the top-k disclosure, and the Instruct floor effect (extreme answers rare). One sentence that all revision work came after submission and was registered before it ran.

## Appendix

- **A. Pre-registered hypotheses.** Table 3 with a "revised" column (submitted vs revised estimate and verdict) [W30–W32]; amendment count 19 including the Instruct replication.
- **B. Controls.** Full-budget capability table (with the developers' numbers), the 16K results, calibration with continued answers, refusal, sycophancy [W33–W36].
- **C. Questions, prompts and readout.** Reused; the top-k note [W37].
- **D. Additional results.** RL-from-base (Table 6 with continued values and the mixed-domain row) [W38]; the SFT stage [W39]; hedging (Table 7) [W45]; interventions in detail: the rerun's table at layer 19 as the new Table 8, the submitted run below it, the steering sentence rewritten [W40–W43, *assumes D4, D5*]; weight updates; representation similarity with intervals [W44]; results not established.
- **E. The Instruct replication in full.** Every registered row, Think vs Instruct (the table from the Instruct draft, provisional).
- **F. Deviations from the plan.** The submitted list, updated [W46–W48], plus the post-submission deviations from the disclosure ledger, one line each.
- **G. Pilot study.** Updated numbers [W49, W50].
- **H. Implementation and compute.** Engines [W51]; GPU-hours including the revision [W52, still to be summed].

## Page budget check

| part | submitted | planned |
|---|---|---|
| Abstract + 1 Intro | ~1.0 | ~1.0 |
| 2 Related work | ~0.6 | ~0.5 |
| 3 Method | ~0.9 | ~1.0 |
| 4 Results | ~2.6 | ~3.2 |
| 5 Instruct (new) | – | ~1.2 |
| 6 Conclusion + future work | ~0.8 | ~0.6 |
| figures/tables slack | | ~0.5 |
| **total** | ~5.9 | ~8.0 |

If it runs over, the first cuts are: Figure 4, then the switch-word paragraph to the appendix, then Table 2 to the appendix.

## Change list for your approval

Every place where your text is changed, cut, replaced or simplified will be listed in `paper_v2/CHANGES.md`: location, your text, the new text, and why (correction, decision Dn, space, or plain style).
