# paper_v2: changes to the author's text (for approval)

Starting point: the submitted Overleaf source (export of Dec 10, 2026, which matches the submitted PDF of Nov 7 apart from extraction artefacts: hyphenation, float placement, citations). Every place where the author's text is changed, cut, replaced or simplified is listed here, in paper order, with the reason:
- **correction**: a number or statement the revision results change;
- **Dn**: follows a PI decision (`docs/eacl_revision_1/pi_pending.md`, all confirmed as (a) on Dec 10);
- **fix k**: one of the PI's fixes to the approved outline (Dec 10);
- **space**: cut or moved to fit 8 pages;
- **plain style**: simplified wording, same content;
- **new**: text that has no counterpart in the submitted paper.

Status of every row: **pending** until the PI approves, unless marked otherwise. Instruct numbers are final (Instruct summary at commit `d97fe99`, Dec 11); the provisional markers are removed.

**Appendix:** revised (rows 63 onward). No gaps left.

## main.tex

| # | author's text | new text | reason |
|---|---|---|---|
| 1 | author block: name, affiliations, email | `\author{Anonymous}` with a comment to restore it at camera-ready | no names in committed files |
| 2 | — | `\prov{}` macro (orange) for provisional Instruct numbers | new (draft only). **Removed Dec 11** with the final Instruct numbers |
| 3 | `\input{sections/future_work}` | removed; Future Work merged into the Conclusion; `\input{sections/instruct}` added | space; new section |

## Abstract

| # | author's text | new text | reason |
|---|---|---|---|
| 4 | "We test the side effects of this stage on other domains, using Olmo 3 7B Think, which releases checkpoints after each training stage (SFT, DPO and RLVR) and 55 from inside the RL run." | split into two sentences, adding "so we can compare RLVR with its own parent" | plain style |
| 5 | "RLVR answers questions about itself more extremely, picking the ends of the scale 40 percent of the time against DPO's 22 percent" | "RLVR picks the ends of the scale more often: 40\% of answers against DPO's 22\% (+0.18 [+0.13, +0.23])" | fix 1, with a note: 40% and 22% are B1's own main-arm levels (RLVR 0.402, DPO 0.221 in `results/sprint/B1/b1_summary.md`), not the rerun's baselines (0.39 / 0.21). Kept, with the CI added. Say if you prefer only +0.18. |
| 6 | "Swapping models halfway ... DPO finishes RLVR's half-written reasoning in about 240 tokens, while RLVR continues DPO's for about 920." | "swapping models halfway through a reasoning trace shows that the model, not the text so far, sets this length" (the 240 / 920 numbers moved to Section 4.2) | space |
| 7 | "removing a direction linked to backtracking halves the thinking but leaves the extremity intact" | "removing a direction linked to backtracking cuts the reasoning by two thirds, while extremity stays" | correction, D4 (1369 → 445 tokens in the larger test) |
| 8 | "These side effects come without a measurable gain on hard maths at our token budget." | "RLVR's capability gain at the full token budget is large on instruction following (+11 and +16 points) but small on maths." | correction, D1, fix 2 |
| 9 | — | Instruct sentence: "On Olmo 3 7B Instruct, a model without a reasoning block, RL gains far more capability but shows neither side effect." | new, D10, fix 5 |

## 1 Introduction

| # | author's text | new text | reason |
|---|---|---|---|
| 10 | para 1: "by narrowing the model's output distribution. The effects of this stage are mixed." and "On domains beyond its training, different behaviour can be observed. Fine-tuning on insecure code causes the model to misalign on unrelated prompts" | split into shorter sentences; "misalign" → "misbehave"; "we discuss specifically the RLVR stage" → "We study the RLVR stage on its own." | plain style |
| 11 | para 2: "It is widely known that reasoning models spend multiple extra tokens..." | "Reasoning models spend many extra tokens..."; the questionnaire sentences start with "Separately,"; "(extremity, how extreme the answers are)" → "*response style*: how extreme the answers are, regardless of their average" | plain style |
| 12 | para 3: "and read each 1--5 answer as a probability distribution instead of a few samples. CommonsenseQA (questions with a fixed answer) serves as the comparison. RLVR answers more extremely and reasons much longer on open questions (Figure, Table)." | the last sentence (results preview with figure/table refs) cut; the rest split into shorter sentences | space, plain style |
| 13 | contribution 1: "picks 1 or 5 on 0.40 of self-report items against 0.22 ... The effect replicates on IPIP-NEO-120 (+0.10 [+0.06, +0.14]) and grows over RL steps (Spearman ρ = 0.57; Section 4.1)" | percentages; the IPIP CI and ρ moved to Section 4.1 | space; the ρ wording is fixed in 4.1 (W3) |
| 14 | contribution 2: "RLVR writes over twice (+626 ...) as much reasoning tokens ... A prefix swap shows ... (+600 tokens on self-report, +60 on commonsense)" | "RLVR's extra reasoning is largest on questions with no fixed answer ... (+626 [+500, +768] tokens). Swapping models mid-reasoning shows that the continuing model, not the text, sets the length." | plain style; "over twice" dropped because +626 is a difference in the gap, not a ratio |
| 15 | contribution 3: "Extremity builds up through the reasoning (+0.04 → +0.15), so truncated reasoning should give less extreme answers. Yet an ablation test suggests that removing a backtracking direction cuts the reasoning from 1175 to 506 tokens but extremity remains intact" | "Extremity builds up during the reasoning. Yet removing a backtracking direction cuts RLVR's reasoning by about 900 tokens, while we find no evidence that extremity falls. This holds against random directions, with 48 items and 5 seeds." | correction, D4 |
| 16 | — | contribution 4 (Instruct) | new, D10, fix 5 |
| 17 | "All hypotheses were pre-specified and those that failed are reported in Appendix A." | "Every hypothesis was registered before its data were collected. This includes three later additions: ... Hypotheses that failed are reported in Appendix A." | new (disclosure of the later additions) |

## 2 Related work

| # | author's text | new text | reason |
|---|---|---|---|
| 18 | "and check refusal and calibration on the same checkpoint pair (Appendix B), where neither cost appears." | "We also check refusal and calibration on the same checkpoint pair." | space (the finding is in 4.4) |
| 19 | "and resampling sentences finds the steps that matter (Bogdan et al.)" | cut (the `bogdan2025thought` citation is now unused) | space |
| 20 | "Following Santurkar et al., we read answers from the model's probabilities over the options." (end of the survey paragraph) | cut here; the same sentence is in the Method's Measures paragraph | space (duplicate) |
| 21 | — | "Length can also be controlled during training: the Olmo 3 developers did so for the Instruct model's preference and RL stages." | new (for the Instruct reading). Source: the Instruct session's draft; **please check against the Olmo 3 report** |
| 22 | "We test the analogous link for extremity in two ways: by truncating the reasoning, which agrees with their finding, and by ablation, which does not." | "...in two ways: truncation agrees with their finding, ablation does not." | plain style |
| 23 | "compare reasoning models with non-reasoning ones" | "compare reasoning models with other models" | fix 5 wording ("non-reasoning") |

## 3 Methodology

| # | author's text | new text | reason |
|---|---|---|---|
| 24 | Models paragraph | rewritten in shorter sentences; stages named in plain words; "four RL-Zero models ... (Math, Code, IF, General)" → "Five further models are trained with RL directly from the base model ... We call them the RL-from-base models"; Instruct added; the sampling sentence moved to a new paragraph | plain style (no "RL-Zero"), D8 (Mix), D10 |
| 25 | Table 1, row "Hard maths / Capability control / 134 / 4" | rows "MATH-500, AIME 24/25 / 560 / 3--32" and "IFEval, IFBench / 841 / 3" | correction, D1 (the full-budget test replaces the 16K one in the main text) |
| 26 | "Probability Readout" paragraph | renamed "Measures"; adds plain definitions of extreme share and reasoning length; "we append the end of the reasoning block" → "we close the reasoning block"; names the readout | plain style |
| 27 | — | "Sampling and Length Limits" paragraph: continuation to 32K/64K, unfinished answers kept as lower bounds, top-$k$ 50 disclosure | new, correction (W5, W29) |
| 28 | Cross-scoring: "discourse tokens such as "But" and "maybe"" | "words that reopen a decision ("Wait", "Hmm", "But", "Alternatively")" | correction (W6: these are the four measured words) |
| 29 | Interventions paragraph: "These tests use 24 A and 25 D items with one seed." | defines ablation, steering and activation patching in plain words; random-direction controls; "The main test uses all 48 A and 50 D items, 5 seeds and layers 15, 19 and 23 ... An earlier, smaller run is reported in Appendix D.5." | correction, D4 |
| 30 | Statistics: "Intervals are 95% percentile bootstraps over items" | names them confidence intervals (CIs); adds the wording rule for CIs that include zero; "pre-specified" → "registered" | plain style, reporting rule |

## 4 Results

| # | author's text | new text | reason |
|---|---|---|---|
| 31 | Figure 1 | interval version, with DPO on commonsense as a dotted line; caption adds the interval sentence | D19 (W21, W22) |
| 32 | "On the 48 self-report items, RLVR picks 1 or 5 in 0.40 of answers against 0.22 for DPO: ... (pre-specified)" | opens with the point sentence; "(pre-specified)" dropped (covered in the Method); percentages; "This does not mean that RLVR is less certain; it means it puts its certainty at the ends" → "So RLVR is not less certain; it puts its certainty at the ends" | plain style |
| 33 | "On the IPIP-NEO-120 dataset, the extreme share rises by ... (pre-specified)." | "The shift holds on IPIP-NEO-120, where the extreme share rises by ..." | plain style |
| 34 | "(Spearman ρ against log step = 0.57 [0.41, 0.86]; Figure 1a)" | "Its rank correlation with log step is ρ = 0.57 [0.41, 0.86] for sampled answers and 0.60 [0.43, 0.88] for the readout plotted in the figure." | correction (W9) |
| 35 | heading "RLVR Overthinks Questions With No Fixed Answer" | "RLVR Thinks Longer on Questions With No Fixed Answer" | plain style |
| 36 | "Across the 2 × 2 grid ... (pre-specified)." and "The self × determinacy interaction is inconclusive (−263 [−481, +49])." | opens with the point sentence; "We find no evidence of an interaction between "about the model" and "no fixed answer" (−263 [−481, +49])." | plain style, reporting rule |
| 37 | "With the reasoning cap and answer format removed, the self-report vs commonsense difference remains (+1149 [+942, +1353])." | "The gap does not depend on our answer format. With no length limit or answer instructions, the self-report vs commonsense difference remains (+1149 [+942, +1353] tokens)." | plain style (point sentence added; the quantity is worded as you wrote it) |
| 38 | Figure 2 | interval version; caption adds the interval sentence | D19 |
| 39 | heading "Part of the model." | "The Model Sets the Length."; opens with the point sentence | plain style |
| 40 | heading "It's not Endless Thinking."; "is not less likely than DPO to end its reasoning"; "like "But" and "maybe""; "against the pre-specified prediction of more than half" | "Not Endless Thinking."; opening point sentence; "is about as likely as DPO"; "such as "Wait", "Hmm" and "Alternatively""; "against our prediction of more than half" | correction (W10: "But" goes the other way, "maybe" is not measured); plain style |
| 41 | Figure 3 caption: "(b, c) Removing ... cuts RLVR's reasoning to DPO's length ... "Seed 2" reruns unmodified RLVR with a new seed ... (24 items, one seed per condition)." | "to below DPO's length"; ""Random ablated" removes a random direction instead (mean of 5 directions). Mean over 48 items and 5 seeds."; interval sentence; Figure 3b, c from the larger test | correction, D4, D19 (W23) |
| 42 | "It is found upon reading the answer after each sentence that RLVR's lead ..." | "RLVR's extremity grows as it reasons. Reading the answer after each sentence, RLVR's lead ..."; "increasingly with the cut" → "more so for later cuts" | plain style |
| 43 | Ablation paragraph (heading "Ablation Shows They Are Linked But Separable"): 1175 → 506 tokens, −669 [−1002, −352], answers change 21% vs 19%, +0.13 [−0.12, +0.37], "rules out ... (about −0.18), but not a partial reduction"; "Since this test is small, we treat this as early evidence." | heading "Ablation Separates the Two"; larger-test numbers: 1369 → 445 (−924 [−1079, −774]), below DPO's 563; specific against random directions (−82 to +28); layers 15 and 23 (−608, −855); answer change 26.9% in both; "we find no evidence that the extreme share falls: +0.026 [−0.049, +0.101]"; rules out removing the whole gap in the same test (+0.178 [+0.106, +0.251]); "cannot rule out a drop of up to 0.05"; the "early evidence" sentence cut | correction, D4 (W12, W19) |
| 44 | "Patching RLVR's prompt activations into DPO at layers 4, 11 and 15 lengthens self-report reasoning by +290 to +350 tokens and lengthens commonsense reasoning far less. ... Thus, part of the behaviour is set before any reasoning." | point sentence first; sizes +231, +200, +116; "more than commonsense" only at layers 4 and 11 (with CIs); no evidence at layer 15 (+57 [−5, +116]); no extremity claim from patching | correction, D6, fix 3 |
| 45 | heading "Controls" / "No Maths Gain at 16K; Refusal and Calibration Differ From Prior Reports." and its paragraph | heading "Capability and Controls"; new paragraph "Capability at the Full Budget" (IFEval +11.2, IFBench +15.9, MATH-500 +2.1, AIME no evidence with bounds; the 16K result as one sentence); the 16K numbers move to Appendix B | correction, D1, fix 2 |
| 46 | "It is not more overconfident on MMLU-Pro (confidence − accuracy gap −0.022 [−0.047, +0.001])" | "it is slightly less overconfident than DPO: its confidence−accuracy gap is smaller by 0.033 [0.010, 0.056]", with the caveat on the 41 unfinished answers | correction, D2 (wording decided Dec 3) |
| 47 | "Truncation does not explain the difference: it affects the long maths problems, not short SQuAD answers. It does limit the maths control, where RLVR's gain may need more than 16K tokens to show." | cut | correction (9–10% of MMLU-Pro answers were also cut off, F3 flag) and superseded by the full-budget test, D1 |
| 48 | — | sycophancy sentence: no evidence that RLVR gives in more often (+0.006 [−0.065, +0.076], 39 items) | new, D8 |
| 49 | "Among RL-Zero models, extremity is highest after Code RL (0.76) and lowest after General RL (0.14; base 0.28), so the LM-judge reward alone is unlikely to explain it" | own paragraph "Reward Domain", point first; "RL-from-base"; adds the mixed-domain model (0.54) | plain style, D8 |

## 5 A Model Without a Reasoning Block (new section)

| # | author's text | new text | reason |
|---|---|---|---|
| 50 | — | the whole section, from the Instruct session's draft, rewritten in the paper's style; acquiescence not claimed; prefix-swap result added; steering failure attributed to the DPO CI; "not a necessary price" reading with the recipe caveat | new, D10, fixes 4, 5, 6 |
| 51 | — | Figure 4 (Think vs Instruct, four panels with 95% CIs), made by `exp/analysis/fig4_instruct.py` from the final Instruct table; the script stops if a plotted Instruct value differs from the text | new (Dec 11) |

## 6 Conclusion and Future Work

| # | author's text | new text | reason |
|---|---|---|---|
| 52 | Conclusion, one long paragraph | two paragraphs in shorter sentences; first sentence now "One round of RL training changed how Olmo 3 7B Think talks about itself"; adds the Instruct sentence; "since this shift crept in gradually after about step 250 instead of showing up all at once" → "since this shift crept in gradually" (step 250 moved to the summary sentence) | plain style, D10 |
| 53 | "But one round of RL training changed how Olmo talks about itself in ways that do not match how it acts." | cut as a sentence; its first half opens the section, its second half is carried by the hedging sentence | plain style |
| 54 | Future Work, "Other Models and Sizes" ("whether they need a reasoning block at all") | replaced: the open question is now deliberation vs recipe; the 32B model for size | correction, D10 (W24) |
| 55 | Future Work, "A Stronger Test of Separability" | deleted (done) | D4 (W25) |
| 56 | Future Work, "Capability at the Full Budget" | deleted (done) | D1 (W26) |
| 57 | Future Work, "Downstream Effects" | kept, shortened; "could matter for over-reliance" → "could encourage over-reliance" | space, plain style |

## Limitations

| # | author's text | new text | reason |
|---|---|---|---|
| 58 | "the RL-Zero models and in-run checkpoints add some independent evidence" | adds the Instruct model; plain names | plain style, D10 |
| 59 | "A 16K budget is below the 32K used in training, and about 28% of hard-maths answers were cut off, so our maths control cannot show that RLVR failed to help." | cut | correction, D1 (W27) |
| 60 | "The interventions use one seed, 24 + 25 items and one layer." | "The interventions are exploratory: they use 48 + 50 items, 5 seeds and three layers, with five random directions as a control, and random directions vary widely in their effect." | correction, D4 (W28) |
| 61 | — | sentences on unfinished answers (lower bounds, "and so are ratios built from them"), the top-$k$ difference, the Instruct floor, and the timing of the later additions | new (W29), D3 phrase |

## References

| # | change | reason |
|---|---|---|
| 62 | added `zhou2023instruction` (IFEval) and `pyatkin2025generalizing` (IFBench) | new citations for the capability test. **Please check both entries** (written from memory of the arXiv records 2311.07911 and 2507.02833) |

## Appendix

Item numbers in brackets (W30 to W51) refer to `docs/eacl_revision_1/writing_pass.md`.

| # | where | author's text | new text | reason |
|---|---|---|---|---|
| 63 | A, intro | "All Pre-Specified Hypotheses"; "recorded every later change as a dated amendment (17 in total)" | "All Registered Hypotheses"; "19 in total; the last two cover this revision and the Instruct replication"; points to the Instruct table | W30, D10. **Approved (PI, Dec 11): keep \"19 in total\"** |
| 64 | A, failures paragraph | "We expected RLVR to be more overconfident and to refuse less; neither held." | "...; it is slightly less overconfident and refuses more." | W31, D2 |
| 65 | Table 3, first row | "Self-report readout \| RLVR more extreme than DPO \| +0.181 ..." | "Self-report items \| ... (sampled answers)", plus a readout row +0.172 [+0.124, +0.221] | W32 (+0.181 is the sampled share) |
| 66 | Table 3, verdicts | "no result", "not established" | "no evidence" | reporting rule |
| 67 | Table 3, RL checkpoints | "A extremity rises with step \| ρ = 0.60 (readout)" | "ρ = 0.57 [0.41, 0.86] sampled; 0.60 [0.43, 0.88] readout"; "A"/"D" spelled out in all rows | W9; plain style |
| 68 | Table 3, RL-Zero rows | "RL-Zero by domain"; "A/D ratio 1.72 [1.08, 2.97], lowest" | "RL-from-base, by domain"; Mix 0.54 added; "General 1.94 [1.03, 4.39]; Mix lowest, 1.83 [0.58, 5.59]; ratios of lengths that are lower bounds" | W32, D3, D8 |
| 69 | Table 3, controls | 16K maths and calibration rows | 16K row kept; new full-budget row; calibration −0.033 [−0.056, −0.010], "opposite"; new sycophancy row | W32, D1, D2, D8 |
| 70 | Table 3, interventions | the submitted M5 rows | the larger test's layer-19 rows (1.35 result; 0.84 no evidence; −924; 0.269 vs 0.269; +0.026) | W32, D4 |
| 71 | Table 3, representation similarity | "−0.022 vs −0.021 (no CIs)" | "layer 19: −0.028 [−0.036, −0.011] vs SFT↔DPO −0.034 [−0.043, −0.013]" | W32, W44 |
| 72 | B, controls | "All compare RLVR with DPO at the models' default sampling settings and a 16K-token budget." | "...default sampling settings." New paragraph "Capability at the Full Budget" and new Table (ours vs developers', 15 scores), with "DPO is 1.7 points below SFT on MATH-500, so RLVR may partly recover ground lost in DPO" | W33, D1 |
| 73 | B, Hard Maths | heading "Hard Maths"; "so this control is weaker than intended." | "Hard Maths at 16K"; "Our earlier control used..."; "was weaker than intended. The full-budget test replaces it." | D1 |
| 74 | B, Calibration | "about 90% confidence at about 65% accuracy ... (0.663 vs 0.635) and its confidence gap is slightly smaller." | the continued numbers (89%, 61 to 64%, 0.636 vs 0.606, gap +0.256 vs +0.285, −0.033 [−0.056, −0.010]), the 12 + 29 unfinished answers, and the sentence on DPO's 29 | W34, D2 |
| 75 | B, new Sycophancy paragraph | — | W36 text, "caves" → "gives in" | D8 |
| 76 | Table 4 | calibration rows −0.022 and −0.023 | +0.256 / +0.285, −0.033 [−0.056, −0.010]; ECE −0.029 [−0.054, −0.006]; new pushback row; caption adds sycophancy | W35, D2, D8 |
| 77 | C, Sampling and Statistics | "...and up to 16K new tokens, with 10 or 20 samples per item." | adds the continuation to 32K/64K, lower bounds, and which experiments sampled with top-$k$ 50 or the pilot's 0.7 / 0.9 | W37 |
| 78 | D.1 | "Reward Domain: RL-Zero Models"; Math 0.314, +0.035; no Mix row | "RL-from-Base Models"; Math 0.333, +0.055 [−0.041, +0.148]; Mix row 0.537, +0.259 [+0.169, +0.345]; IF "a small rise, with the lower limit of the CI near 0"; "241 of the Math model's 246 capped answers never finish"; "lower bounds" | W38, D3, D8 |
| 79 | D.2 | "The midpoint share does not change (−0.003 [−0.049, +0.043])" | "We find no evidence that the midpoint share changes (...)" | reporting rule |
| 80 | D.3 | "39 are unchanged by the matched prompt; the 20 that change" | "41 are unchanged ...; the 18 that change"; adds the pilot's sampling | W39. **Approved (PI, Dec 11): use the continued numbers.** The SFT 0.455 / DPO 0.203 pair is still the submitted value (no continued value in the F3 summary) |
| 81 | D.4, Table 7 | SFT row "0.266 \| 3.209" | "0.265 \| 3.246" | W45 |
| 82 | D.5 text | "All interventions act ... with one seed, on 24 self-report and 25 commonsense items ... First, rerunning RLVR with a new seed ... Second, adding the RLVR−DPO offset raises extremity in both directions ..." | describes the larger test; three points: answer change 0.269 each (W41); the W40 steering text, split into short sentences; the patching sentences (layers 4 and 11 more than commonsense, not at 15, none at 19 and 23), with a pointer to the deviation | W40, W41, W42, D4, D5, fix 3 |
| 83 | Table 8 | the submitted rows only | the larger test at layer 19 (and patching at 4 to 23) in a first block; the submitted rows unchanged in a second block, labelled "as submitted" | W43, D4. **D7 still open:** please check the typeset second block against the submitted PDF for rows shifted by one |
| 84 | D.6 | the "Placeholder: the existing M1 heatmap" comment; one long sentence on the top-10 matrices | comment removed; sentence split | plain style |
| 85 | D.7 | "The planned confidence intervals were lost to a storage bug, so we report point estimates only. ... (−0.022) and SFT↔DPO (−0.021), so there is no RLVR-specific gap." | W44 text (layer 19 with CIs; "we find no evidence of a gap specific to RLVR at the last prompt token") | W44 |
| 86 | E, Deviations | six numbered items in one paragraph | two groups. Submitted: (1) to (7), with W46, W47 and W48(7). Revision: (8) continuation (W48), plus the six ledger rows in plain words: the validity-check rule, the AIME 2025 source, the engine check, the α = 2 controls not continued, patching at layers 4 and 11 (not blind), and the cross-scoring rerun | W46, W47, W48, the Dec 10 ledger rows. The Mix relabel is folded into (2) and the pilot's top-$k$ 50 continuations into (7) |
| 87 | F, Pilot | "at temperature 0.7 with a 4K-token cap"; "only one of 8 trait means crossed it"; "(+577 tokens, median paired difference [426, 818]) ... (+50 [31, 71])"; "pre-specified tests" | adds top-p 0.9 and top-$k$ 50 and that capped answers were continued; "none of the 8"; "+730 [436, 869]" and "+50 [34, 73]" (continued); "registered tests" | W49, W50. **Approved (PI, Dec 11): continued numbers** |
| 88 | G, Compute | "Generation used vLLM and teacher-forced scoring used Hugging Face Transformers ... for a total of about 70 GPU-hours." | W51 text; "The submitted experiments took about 70 GPU-hours. The revision took at most about 360 GPU-hours of notebook time (about 300 for Think and 60 for Instruct). This is an upper bound: it counts each notebook from start to end, including idle time." | W51, W52 (PI, Dec 11: notebook time from both status files, as an upper bound). Sessions and the sum by phase: `docs/eacl_revision_1/gpu_hours.md` |
| 89 | H, new | — | "The Instruct Replication in Full": every registered Instruct row next to Think's value. Acquiescence is in the table only, not in the text | new, D10, fix 4 |

## Final Instruct numbers (Dec 11)

| # | where | before | now | reason |
|---|---|---|---|---|
| 90 | Section 5 and Appendix H | every Instruct number in orange (`\prov{}`) | plain. All of them checked against the final Instruct summary (`d97fe99`): none changed. The rows that moved in that commit (the six cap ratios, SYC bounds) are not cited in the paper | final numbers |
| 91 | Section 5, capability | "+3.7 on IFEval and +2.7 on IFBench" | "+3.7 [+1.9, +5.5] on IFEval and +2.7 [+0.3, +5.1] on IFBench" | key numbers with CIs |
| 92 | Section 5, mechanisms | "Patching RL's prompt activations into DPO does not lengthen self-reports (−8 [−40, +12] tokens)." | "We find no evidence that patching RL's prompt activations into DPO lengthens self-reports more than commonsense answers (−8 [−40, +12] tokens)." | reporting rule; the registered quantity is the self-report minus commonsense difference |
| 93 | Section 5, mechanisms | — | "Instruct barely deliberates on these questions (about 50 to 70 tokens before the answer), so effects tied to deliberation have little room to appear." | the Instruct writing-pass flag (PI, Dec 4), limited to these questions as its scope note says |
| 94 | Section 5 | — | "(Figure 4)" reference in the extremity paragraph | new figure |
| 95 | Appendix H, table | "Patching lengthens self-reports (tokens, layer 19)"; the provisional note in the intro and caption | "... more than commonsense (tokens, layer 19)"; provisional notes removed | as row 92 |
| 96 | Appendix D.3 | "(SFT 0.455, DPO 0.203)" | the same, with a footnote: "These two values are as submitted; no value with continued answers exists for them." | PI, Dec 11 |
| 97 | Abstract | "swapping models halfway through a reasoning trace shows" | "swapping models mid-reasoning shows" | the EACL limit of 200 words for the abstract (was 202, now 198) |

## Review pass (Dec 13): reviews BdmR and W2r7, EACL rules

Full old and new texts, line numbers and sources: `docs/eacl_revision_1/review_changes_log.md` (same numbering, R1 to R21).

| # | item | reviewer / rule | where (new line) | change | status |
|---|---|---|---|---|---|
| R1 | 6 + 4 | BdmR / W2r7 (items 4, 6) | sections/abstract.tex:2 | Reinforcement learning with verifiable rewards (RLVR) trains models on tasks with checkable answers, such as m… | pending |
| R2 | 4 + 6 | item 4 (headline wording); item 6 (word budget) | sections/abstract.tex:2 | RLVR also thinks longer on questions with no fixed answer; swapping models mid-reasoning shows that the model,… | pending |
| R3 | 5 | W2r7 / BdmR (item 5: +626 is a difference-in-differences) | sections/introduction.tex:13 | \item \textbf{Longer thinking on open questions.} On questions with no fixed answer, RLVR reasons 600 to 800 t… | pending |
| R4 | 4 | BdmR / W2r7 (item 4: 'separated' overclaims) | sections/introduction.tex:14 | \item \textbf{Removing most of the extra reasoning does not remove the extremity shift.} Extremity builds up d… | pending |
| R5 | 1 | BdmR / W2r7 (item 1: reverse-keying cancels acquiescence, not extremity) | sections/results.tex:15 | Reverse-keying does not hide the shift, since an extreme answer stays extreme when the scale is flipped. Trait… | pending |
| R6 | 2 | BdmR / W2r7 (item 2: bring SFT into the main text) | sections/results.tex:18 | The shift holds on IPIP-NEO-120, where the extreme share rises by $+0.095$ [$+0.055$, $+0.138$]. Across stages… | pending |
| R7 | 4 | item 4 (heading) | sections/results.tex:76 | \paragraph{Removing the Reasoning Does Not Remove the Shift.} Removing the backtracking direction removes most… | pending |
| R8 | 3 | BdmR / W2r7 (item 3: failed registered prediction in the main text) | sections/results.tex:77 | We had registered that ablation would change fewer than 10\% of answers. This failed: 26.9\% of answers change… | pending |
| R9 | 4 | item 4 (closing sentence of 4.3) | sections/results.tex:82 | We read this as two effects that grow together during RL; removing most of the extra reasoning does not remove… | pending |
| R10 | 8 | BdmR / W2r7 (item 8: is the build-up general?) | sections/instruct.tex:19 | At sentence ends, Instruct RL is \emph{more} ready than DPO to start its answer ($+0.086$ [$+0.073$, $+0.099$]… | pending |
| R11 | 7 | BdmR / W2r7 (item 7: scope to this RL stage) | sections/conclusion.tex:4 | In Olmo 3 7B Think, one RL stage, which mixes verifiable rewards with an LM-judge reward, changed how the mode… | pending |
| R12 | 7 | item 7 (scope) | sections/conclusion.tex:4 | On Olmo 3 7B Instruct, where RL gains far more capability, neither effect appears. We cannot say whether verif… | pending |
| R13 | 7 | item 7 (drop the hedging claim) | sections/conclusion.tex:6 | Our results show that self-reports can shift for reasons unrelated to what we try to measure. We should theref… | pending |
| R14 | 11 | BdmR (prompt and scale) / W2r7 (question format) / item 11 (self-specificity, one RL stage) | sections/limitations.tex:6 | We study one model family at one size, with one main RL run. The RL-from-base models, the checkpoints from ins… | pending |
| R15 | 14 | EACL rule (papers must not refer reviewers to documents they cannot see) | appendix/appendix.tex:6 | Table~\ref{tab:scorecard} summarises every hypothesis on Think with its estimate and verdict, including those … | pending |
| R16 | 10 | BdmR / W2r7 (item 10: readout formula) + correction | appendix/appendix.tex:163 | and read the next-token probabilities of the five digit tokens ``1''--``5''. With $\ell_k$ the log-probability… | pending |
| R17 | 1 + 11 (C1, C3) | BdmR / W2r7 (items 1 and 11: post hoc checks) | appendix/appendix.tex:201 | \subsection{Post Hoc Checks: Keyed Trait Means and Third-Person Items} \label{app:keyed}  These checks were no… | pending |
| R18 | 9 | BdmR / W2r7 (item 9: old single-seed intervention run) | appendix/appendix.tex:290 | \multicolumn{4}{@{}l}{\textit{Earlier run, as submitted (24 + 25 items, one seed, top-$k$ 50): replaced by the… | pending |
| R19 | 9 | item 9 (caption) | appendix/appendix.tex:302 | Random directions have the offset's size; their rows give the range over the 5 directions. The earlier single-… | pending |
| R20 | 14 + 15 | EACL rule (self-contained paper; Responsible NLP checklist B: licences) | appendix/appendix.tex:365 | This is an upper bound: it counts each notebook from start to end, including idle time. The full registration,… | pending |
| R21 | 13 | item 13 (cite the Nature version) | references.bib:66 | @article{deepseek2025r1,   title    = {{DeepSeek-R1} incentivizes reasoning in {LLMs} through reinforcement le… | pending |
| R22 | F1 (C3 framing) | PI follow-up 1, answering item 11 / C3 | sections/results.tex:15 | What grows is their distance from the midpoint ($+0.20$ [$+0.11$, $+0.28$]; post hoc, Appendix~\ref{app:keyed}… | pending |
| R23 | F1 (C3 framing) | PI follow-up 1 | sections/conclusion.tex:4 | In Olmo 3 7B Think, one RL stage, which mixes verifiable rewards with an LM-judge reward, changed how the mode… | pending |
| R24 | F1 (C3 framing) | PI follow-up 1 | sections/conclusion.tex:9 | Second, we measure extremity on rating items, about the model itself and about people in general. Future work … | pending |
| R25 | F4 (Fig 1 SFT line) | PI follow-up 4, answering item 2 | sections/results.tex:10 | and the final RLVR model; the dashed line is DPO and the dotted line is SFT with DPO's system prompt. | pending |
| R26 | F2 (readout correction) | PI follow-up 2 (correction found under item 10) | appendix/appendix.tex:347 | (14) We reran cross-scoring on RLVR's continued traces. The earlier numbers were reproduced first, and none of… | pending |
| R27 | F3 (citations) | PI follow-up 3 | sections/results.tex:88 | On AIME~\citep{hf2025aime2024, allenai2026aime, matharena2026aime2025} we find no evidence of a gain | pending |
| R28 | F3 (citations) | PI follow-up 3 | appendix/appendix.tex:108 | On 39 ARC~\citep{clark2018think} and MMLU~\citep{hendrycks2021mmlu} items | pending |
| R29 | F3 (citations) | PI follow-up 3 | appendix/appendix.tex:238 | We asked 100 open factual questions (TriviaQA; \citealp{joshi2017triviaqa}) | pending |
| R30 | F3 (citations) | PI follow-up 3 | appendix/appendix.tex:321 | on 40 Alpaca questions~\citep{taori2023alpaca}. | pending |
| R31 | F3 (licence fix) | EACL rule (checklist B2); found while citing the AIME cards | appendix/appendix.tex:368 | Alpaca, from which we take 40 questions, under CC BY-NC 4.0; and the AIME 2025 copy used in the 16K control un… | pending |
| R32 | F3 (bib entries) | PI follow-up 3 | references.bib:420 | @article{pyatkin2025generalizing,   title   = {Generalizing Verifiable Instruction Following},   author  = {Py… | pending |
| R33 | F4 (Fig 1 SFT line) | PI follow-up 4 | figures/fig1_dose_ci.pdf | Panel (a) adds SFT (DPO's prompt) as a dotted line with its 95% band, 0.471 [0.394, 0.548]; y-axis to 0.66; one-row legend | pending |
