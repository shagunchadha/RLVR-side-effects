# F6 summary: figures with intervals, and Benjamini–Hochberg values (registration amendment 18, F6)

**Status: done** (Dec 4, 2026, CPU). B4 base enters no figure and no BH family. It arrived on Dec 4; its numbers are in the F3 summary, and this file was checked again: nothing here changes. Details fixed beforehand: eighteenth note.

- **Figures:** `results/eacl_revision_1/figures/`, PDF and PNG, with every plotted value and interval in `values.csv`. Code: `exp/analysis/f6_figures.py`.
- **BH:** `bh.md`, `bh.json`. Code: `exp/analysis/f6_bh.py`.
- No paper file was touched.

## Reproduction check

**All 65 submitted points are reproduced** at their printed precision, before any interval was computed. Figure 2 and Figure 3b, c were checked against the numbers printed on the submitted figures; Figure 1 and Figure 3a, which print none, against the committed B5 and M3 summaries. One point (Figure 2, commonsense, RLVR on RLVR's prefix) is an exact tie, 259.5, printed as 260; the check accepts a tie rounded either way.

## Figures

| file | data | what is new |
|---|---|---|
| `fig1_dose` | B5, submitted | CI on every point and on the DPO line |
| `fig1_dose_postfreeze` | same, plus the B5-matched DPO reference | adds DPO on commonsense: 488 [429, 557] tokens |
| `fig2_prefix_swap` | PH, submitted | CI on every bar. There is no second version: PH had no capped generation, so nothing changed |
| `fig3_trajectory_ablation` | M3 and M5, submitted | CI on every point and bar; the band is the submitted one |
| `fig3_trajectory_ablation_postfreeze` | M3, and F2 at layer 19 for (b, c) | 48 items × 5 seeds; a random-direction ablation instead of "seed 2" |

**Figure 3 (b, c), submitted and post-freeze:**

| | M5 (24 items, 1 seed) tokens | F2 (48 items, 5 seeds) tokens | M5 P(extreme) | F2 P(extreme) |
|---|---|---|---|---|
| RLVR | 1175 [914, 1469] | 1369 [1214, 1530] | 0.37 [0.17, 0.57] | 0.39 [0.29, 0.49] |
| RLVR, backtracking ablated | 506 [407, 660] | 445 [421, 470] | 0.50 [0.29, 0.70] | 0.41 [0.32, 0.50] |
| RLVR, random direction ablated (mean of 5) | – | 1335 [1207, 1469] | – | 0.35 [0.26, 0.44] |
| RLVR, seed 2 | 1382 [1078, 1702] | – | 0.46 [0.26, 0.67] | – |
| DPO | 523 [470, 580] | 563 [524, 607] | 0.14 [0.02, 0.28] | 0.21 [0.13, 0.29] |

**These intervals are not tests of the differences.** They include differences between items, so the bars and lines of two models can overlap while the paired difference is a clear result. Examples: Figure 1a, where the final RLVR and the DPO interval touch at 0.30 although the paired readout difference is +0.172 [+0.124, +0.221], and the first tenths of Figure 3a. The captions below say so.

### Caption notes for the writing pass (suggestions; no paper text changed)

- **All figures:** "Error bars and shaded reference lines are 95% bootstrap intervals over items. They include differences between items; paired differences are in the text."
- **Figure 1b, post-freeze:** "The dotted line is DPO on the same commonsense items."
- **Figure 3b, c, post-freeze:** "Mean over 48 items and 5 seeds. 'Random ablated' removes a random direction instead (mean of 5 directions)." The sentence on seed 2 and "24 items, one seed per condition" go. "Cuts RLVR's reasoning to DPO's length" should be "to below DPO's length" (F2: 118 tokens shorter than DPO [75, 162]).

## Benjamini–Hochberg beside Holm

**BH changes no reading:** in no row do Holm and BH fall on different sides of 0.05. The recomputed Holm values equal the committed ones.

- **B1:** H1 (extreme answers) Holm 3.5e-7, BH 3.5e-7; H2 (acquiescence) Holm 0.055, BH 0.055.
- **Pilot, family 1 (behaviour) and family 2 (8 traits):** every adjusted p is at least 0.25 under both, on the submitted rows and on the rows continued in F3. The smallest BH values are 0.25.
- BH is reported only; verdicts stay CI-based.

## Flags for the writing pass (found while matching numbers)

1. **Table of results, first row:** "+0.181 [+0.131, +0.233]" is labelled "Self-report readout", but it is the share of **sampled** answers in {1, 5} (B1-H1). The readout difference is +0.172 [+0.124, +0.221]. The text of Section 4.1 has both right.
2. **Section 4.1, Figure 1a:** the figure plots the readout, but the quoted Spearman 0.57 [0.41, 0.86] is for the sampled share. The readout's is 0.60 [0.43, 0.88].
3. **Section 4, ablation:** "the whole RLVR − DPO difference (about −0.18)" is the sampled difference, while the ablation effect is on the readout. On the readout it is −0.17. The conclusion is the same: F2's ablation interval, [−0.049, +0.101], rules out both.
