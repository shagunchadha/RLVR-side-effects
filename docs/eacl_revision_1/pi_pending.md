# Think: decisions pending with the PI (Dec 6, 2026)

Each decision unlocks entries in `writing_pass.md` (numbers in brackets). The first option is the recommended one. None of them changes a registered quantity or verdict; they decide what the paper prints and how. The Instruct decisions are separate: `docs/eacl_revision_1_instruct/pi_pending.md` on `eacl_revision_1_instruct`.

## Claims that change

**D1. Hard maths, the abstract's last sentence** [1, 15, 26, 27, 32, 33]. At 32K, with continuations to 64K, RLVR is +2.1 [+0.9, +3.3] points better on MATH-500, matching the developers' gap of 2.7. It shows no evidence of a gain on AIME 2024 (−0.5) or AIME 2025 (−2.7). By the registered rule, "no better at hard maths" is contradicted on MATH-500 (flagged Nov 30, deferred).
- (a) Keep the 16K result, add F1 next to it, and rewrite the abstract as "only a small maths gain at the full budget".
- (b) Drop the maths claim from the abstract and keep both results in 4.4 and App. B.
- (c) Keep the 16K wording, with F1 in the appendix only. Not recommended: the abstract would then state something the full-budget run contradicts.

**D2. Calibration with continued answers** [16, 34, 35, 32]. The wording is already decided (Dec 3): "slightly less overconfident than DPO", with its caveat, and not a headline. Still to decide: do Table 4 and App. B print the continued numbers (gap −0.033 [−0.056, −0.010], n = 300) in place of the submitted ones (−0.022, n = 281)?
- (a) Print the continued numbers, with the caveat sentence.
- (b) Keep the submitted numbers and give the continued ones in a footnote.

**D5. App. D.5, "the offset raises extremity in both directions"** [40, 41]. This is not supported at α = 1 in F2: RLVR −offset +0.040 [−0.035, +0.115], and DPO +offset is no different from random directions. At α = 2 both directions do raise extremity, at all three layers.
- (a) Rewrite it as in item 40.
- (b) Delete the sentence.

## Which run is the main one

**D4. Interventions: F2 (48 + 50 items, 5 seeds, 3 layers, random-direction controls, no top-k) or the submitted M5 (24 + 25 items, 1 seed, top-k 50)** [4, 8, 12, 19, 23, 25, 28, 32, 43]. Every Section 4 claim holds under F2. The ablation result is tighter (+0.026 [−0.049, +0.101]) and is now specific: random directions do not shorten reasoning.
- (a) F2 as the main test and M5 in the appendix. Figure 3b, c become the post-freeze version, and Future Work's "stronger test" paragraph is deleted.
- (b) Keep M5 as the main test and add F2 as a robustness check in the appendix.

**D6. Section 4.3 patching sentence** [13]. The F2 sizes are +116 to +231 tokens, not +290 to +350. Self-report is lengthened more than commonsense at layers 4 and 11 only; at layer 15 there is no evidence.
- (a) Use the F2 numbers and say "at layers 4 and 11".
- (b) Keep the submitted numbers and add the F2 range in brackets.

**D19. Figures with intervals** [21–23]. All 65 submitted points are reproduced.
- (a) Replace Figures 1–3 with the interval versions, captioned as in items 21–23, and use the post-freeze versions of 1b and 3b, c if D4 is (a).
- (b) Keep the submitted figures and put the interval versions in the appendix.

## Numbers that need marking

**D3. B4 (RL-Zero) on continued answers** [18, 32, 38]. No B4 verdict changes. Which values do Table 6 and Table 3 print?
- (a) The continued values. Mark the length ratios as "ratios of lengths that are lower bounds, because some answers never end".
  - Is that phrase right? On Dec 4 you said "length ratios are marked as lower bounds". The *lengths* are lower bounds, but a ratio can move either way, so I suggested this phrase and have had no reply.
- (b) The submitted values, with the continued ones in a footnote.
- Two A-length differences changed size (outside their submitted CIs), in the same direction: General − Math −17,766 (was −1,919) and Mix − Math −24,993 (was −6,854). They are not in the paper's tables. If they ever go in, they need the same marking.

**D18. B5 slope difference with the matched DPO reference** [11]. Submitted +0.165 [+0.126, +0.203]; with a DPO commonsense reference sampled like B5, +0.170 [+0.136, +0.205]. Same verdict.
- (a) Keep +0.165 and add the matched value in the appendix.
- (b) Replace it with +0.170.

## Scope and space

**D8. Run cut parts (F4): RL-Zero Mix and the sycophancy test** [18, 32, 36, 38, 46]. Mix: P(extreme) 0.537, +0.259 vs base; it does not change B4-H ("not supported"). Sycophancy: no evidence that RLVR caves more (+0.006 [−0.065, +0.076], 39 items).
- (a) Add both: one row in Table 6, one paragraph in App. B, two rows in Table 3, and Deviation (2) rewritten.
- (b) Report them in Deviations only.

**D9. Page budget.** The main text already fills its pages, and D1, D4 and the Instruct section all add text. Decide what moves to the appendix. A proposal: keep 4.4 to the one-sentence F1 addition, put the F2 details in D.5, and settle the Instruct section's placement with Instruct (its pending item 3).

**D10. Instruct replication** (Instruct's list, items 3–5 and 10). It contradicts Future Work's framing ("whether they need a reasoning block at all" and "not specific to a reasoning model"). Decide its placement and whether it reaches the abstract or the introduction; this also decides the amendment count in App. A (18 or 19). Paper items affected: [2, 14, 24, 30].

## Only you can do

**D7. Table 8 in the typeset PDF.** The text extraction shows the A- and D-token columns shifted down one row from "RLVR, −offset" and "patch, layer 4". Check the typeset table. If it is shifted, it's an erratum; if D4 is (a), the table is replaced anyway.

**D11. Who pastes the edits into the paper source**, which is not in the repository. Once D1–D10 are decided, I can turn `writing_pass.md` into final paste-ready text (LaTeX if you send the source).

## Earlier questions still open

- **"Stop at Dec 9"** (start of Dec 9?): moot, because Math finished on Dec 6.
- **The phrase for the B4 ratios:** part of D3.
