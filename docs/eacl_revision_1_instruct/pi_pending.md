# Instruct: decisions pending with the PI (Dec 6)

Writing pass for the Instruct part (amendment 19). Draft: `docs/eacl_revision_1_instruct/replication_section.md`
(commit `a461cb6`). Nothing below changes a registered quantity or verdict; these are writing choices.

## Text beyond the registered verdicts (keep or delete)

1. **Floor sentence.** "Extreme ratings are rare on this ladder for both DPO and RLVR (2.9% and 2.2% of sampled
   answers), so the test can only detect a rise from a low base." Interpretation, not a registered verdict.
2. **"Reading" paragraph.** Says the result is consistent with the shift being tied to RLVR's long deliberation on
   Think, but that recipe differences (length-controlled DPO and RLVR on Instruct) prevent separating explanations.

## Placement and scope

3. **Where it goes.** Main-text section (about one page) plus an appendix table, or appendix only with one sentence
   in the main text and in Future Work (which the B1-H1 row says this result contradicts: "not specific to a
   reasoning model").
4. **Who pastes it into the paper file.** The paper source is not in the repository; the draft uses placeholders
   (§X, Table Y). The Think session is coordinating shared files.
5. **Abstract / introduction.** Whether the headline ("does not generalise to Olmo 3 7B Instruct") appears there.

## Rows left out of the main text (include or not)

6. **B7 hedging (descriptive):** RLVR hedges most in its answers (0.228 per 100 words vs DPO 0.167) but rates itself
   least hedging (3.00 vs 3.07). Currently table-free and not in the text.
7. **M3b probe (descriptive):** the answer is readable from the prompt end above baseline for both RLVR and DPO
   (Think: RLVR only). Not in the text.
8. **M4 persona directions:** in the appendix table only (not stable; RLVR 25 of 60 above 0.8).
9. **M3a settle and wrap-up:** no difference / too few wrap-up onsets (RL 1, DPO 9). Appendix table only shows the
   build-up row; add the other two?

## Branch

10. **Merging `eacl_revision_1_instruct`.** Its results, docs and the registration notes (amendment 19) live only on
    this branch. Merge into `eacl_revision_1` before submission, or leave separate and cite the commit? Shared files
    it touches: `docs/sprint/registration-2026-10-27.md` (amendment 19 notes), `exp/revision/scorers.py` (Windows
    time limit), `exp/run.py`, `exp/jobs/F2_interventions.py`, `exp/jobs/M3_settle.py`, `exp/jobs/PH_handoff.py`,
    `exp/revision/f2_parity.py` (Think hashes pinned by tests).

## Depends on a Think decision

11. **F2 Think comparison numbers.** The draft cites the submitted M5 steering values (+0.350 RLVR −offset,
    +0.184 DPO +offset). If the PI picks F2 as the main run (Think pending list D4/D5), they become +0.040
    [−0.035, +0.115] and +0.152 [+0.085, +0.220] (layer 19), and the Instruct sentence changes from "Think 0.35 and
    0.18" to those values. The Instruct verdict (does not replicate) does not change.
12. **Abstract, Future Work, amendment count:** proposed wording is in the draft (section "Proposed wording
    elsewhere"); it depends on item 5.
