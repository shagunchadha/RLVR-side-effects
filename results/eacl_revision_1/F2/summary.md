# F2 summary: interventions (registration amendment 18, F2)

**Status: in progress.** The engine check is done; the F2 production job has not run.

## Must be reported here (PI instructions, Dec 1–2)

- **Engine check, in full:**
  - parity v1: passed, but set aside as uninformative;
  - parity v2: failed under its rule, verdict not rescored; its √2 flaw was found after the result;
  - M5 reproduction run 1 (registered sampling, no top-k): not reproduced, 11 of 31 misses, one claim broken;
  - M5 reproduction run 2 (top-k 50, chosen after run 1's result): reproduced, 7 of 31 misses.
  - Sources: the fourth to sixth notes to amendment 18 and the Dec 1–2 ledger entries.
- **Sampling:** F2 samples without top-k, as registered. The submitted M5 sampled with HF's default top-k 50; disclose this.
- **App. D.5 under the CI rule, whatever F2 shows.** Report this comparison explicitly:

  | | RLVR −offset (α = 1), Δ P(extreme) | DPO +offset (α = 1), Δ P(extreme) |
  |---|---|---|
  | submitted M5 (HF, top-k 50, 24 items, 1 seed) | +0.350 [+0.125, +0.578] | +0.184 [−0.013, +0.390] |
  | reproduction run 1 (vLLM, no top-k) | −0.003 [−0.219, +0.200] | +0.078 [−0.070, +0.229] |
  | reproduction run 2 (vLLM, top-k 50) | +0.043 [−0.144, +0.227] | +0.053 [−0.081, +0.206] |
  | F2 (no top-k, 48 + 50 items, 5 seeds, layer 19) | pending | pending |

  Run 1 suggests App. D.5 may depend on top-k 50. If F2 gives "no evidence" in either direction, tell the PI.
- **Section 4 ablation vs the −0.18 RLVR−DPO gap:** report F2's ablation Δ P(extreme) against that gap. In run 1 its interval did not rule out −0.18. Sampling audit, item 1, in `docs/eacl_revision_1/known_issues.md`.
- **F2 is the like-for-like test of sampling-audit items 1–3** (same sampling as B1: 0.6 / 0.95, no top-k). State each claim's verdict under the CI rule:
  1. Section 4: "the interval rules out the ablation removing the whole RLVR−DPO difference (about −0.18)", F2's layer-19 ablation Δ P(extreme) vs F2's own RLVR − DPO baseline gap (primary), and vs the submitted −0.181 beside it (addendum to the fourteenth note);
  2. App. D.5: "adding the offset raises extremity in both directions", F2's α = 1 RLVR −offset and DPO +offset Δ P(extreme);
  3. Figure 3: "extremity survives ablation", F2's ablation Δ P(extreme), and the registered contradiction rule (negative with a CI below 0 and below the random-ablation control).
- **Random-ablation strength:** report the mean removed norm per token, real vs each random direction (prep metadata in the shards). At layer 19 the real direction removes about 2.8 per token and the random ones 1.2–2.8 (mean 1.7), so the random-ablation control is on average weaker than the real ablation; say so next to the specificity result.
- **Alpha = 2 random controls not continued past 32,768 (fifteenth note):** report the cap rate of every condition, the number not continued, the 65K continuations kept, and the alpha = 2 specificity with its bounds. If the bounds span 0, the Table 8 alpha = 2 row reads "unresolved (bounds [...])" for that outcome.
